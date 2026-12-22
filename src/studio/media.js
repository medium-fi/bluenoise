import { crop } from './framing.js';

// A camera permission prompt or file decode can outlive the source selection.
// Only the latest acquisition may attach media or report a failure.
export function mountMedia({ video, setSource, clearCapture, showNotice }) {
  const $ = (id) => document.getElementById(id);
  let stillImage = null;
  let fileURL = null;
  let acquisition = 0;

  // Count decoded frames so a high refresh display doesn't render a 24 fps
  // video two or three times for each picture.
  let videoSerial = 0;
  if (video.requestVideoFrameCallback) {
    function decoded() {
      videoSerial++;
      video.requestVideoFrameCallback(decoded);
    }
    video.requestVideoFrameCallback(decoded);
  }
  const frameNumber = () => (video.requestVideoFrameCallback ? videoSerial : video.currentTime);

  function releaseMedia() {
    clearCapture();
    stillImage = null;
    video.srcObject?.getTracks().forEach((track) => track.stop());
    video.pause();
    video.srcObject = null;
    video.removeAttribute('src');
    video.load();
    if (fileURL) URL.revokeObjectURL(fileURL);
    fileURL = null;
  }

  function dispose() {
    acquisition++;
    $('camera').disabled = false;
    releaseMedia();
  }

  function useDemo() {
    dispose();
    setSource('demo');
  }
  $('demo').addEventListener('click', useDemo);
  $('camera').addEventListener('click', async () => {
    if (video.srcObject) {
      useDemo();
      return;
    }
    if ($('camera').disabled) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      showNotice('Camera access needs localhost or HTTPS in a browser that supports it.');
      return;
    }
    const request = ++acquisition;
    $('camera').disabled = true;
    showNotice('Waiting for camera permission…');
    try {
      const acquired = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 2048 },
          height: { ideal: 1536 },
          frameRate: { ideal: 60 },
          facingMode: 'user',
        },
        audio: false,
      });
      if (request !== acquisition) {
        acquired.getTracks().forEach((track) => track.stop());
        return;
      }
      releaseMedia();
      video.srcObject = acquired;
      video.loop = false;
      await video.play();
      if (request !== acquisition) return;
      setSource('camera', 'Camera');
      acquired.getVideoTracks()[0].addEventListener('ended', () => {
        if (request === acquisition && acquired === video.srcObject) {
          useDemo();
          showNotice('The camera disconnected. Returned to the scene.');
        }
      });
    } catch (error) {
      if (request !== acquisition) return;
      if (video.srcObject) useDemo();
      showNotice(
        error.name === 'NotAllowedError'
          ? 'Camera access was declined. Allow it in your browser to try again.'
          : 'Could not open the camera. It may be in use or disconnected.'
      );
    } finally {
      if (request === acquisition) $('camera').disabled = false;
    }
  });
  $('upload').addEventListener('click', () => $('file').click());
  $('file').addEventListener('change', async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    event.target.value = '';
    dispose();
    const request = acquisition;
    fileURL = URL.createObjectURL(file);
    try {
      if (file.type.startsWith('image/')) {
        const image = new Image();
        image.src = fileURL;
        await image.decode();
        if (request === acquisition) {
          stillImage = image;
          setSource('image', file.name);
        }
      } else {
        video.src = fileURL;
        video.loop = true;
        await video.play();
        if (request === acquisition) setSource('file', file.name);
      }
    } catch {
      if (request === acquisition) {
        useDemo();
        showNotice('This file could not be decoded. Try a JPG, PNG, MP4, or WebM.');
      }
    }
  });

  function draw(ctx, view, source) {
    const image = source === 'image';
    const input = image ? stillImage : video;
    if (!input || (!image && (video.readyState < 2 || !video.videoWidth))) return false;
    const mirror = source === 'camera' && $('mirror').checked;
    const width = image ? input.naturalWidth : video.videoWidth;
    const height = image ? input.naturalHeight : video.videoHeight;
    const region = crop(view, width, height, mirror);
    ctx.save();
    if (mirror) {
      ctx.translate(ctx.canvas.width, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(input, ...region, 0, 0, ctx.canvas.width, ctx.canvas.height);
    ctx.restore();
    return true;
  }

  return { draw, frameNumber, useDemo, dispose };
}
