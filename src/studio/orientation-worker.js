// Only one triangulation runs at a time. A reset detaches the old worker
// so a late reply can never color a different source.
export function orientationWorker(create, onColors, onError) {
  let worker = null,
    busy = false,
    dots = null,
    ids = null;

  function reset() {
    worker?.terminate();
    worker = dots = ids = null;
    busy = false;
  }

  function start() {
    const active = create();
    active.onerror = () => {
      if (worker === active) onError();
    };
    active.onmessage = ({ data }) => {
      if (worker !== active) return;
      busy = false;
      if (data.type === 'error') onError();
      else onColors(ids, data.colors);
    };
    return active;
  }

  function request(nextDots, nextIds, { width, height }, light, held) {
    if (busy || dots === nextDots) return;
    // A held CPU solve may return identical sites in new buffers.
    if (
      held &&
      dots?.length === nextDots.length &&
      nextDots.every((value, i) => value === dots[i]) &&
      nextIds.every((value, i) => value === ids[i])
    ) {
      dots = nextDots;
      return;
    }
    worker ??= start();
    dots = nextDots;
    ids = nextIds;
    busy = true;
    const copy = dots.slice().buffer;
    worker.postMessage({ type: 'orientation', dots: copy, width, height, light }, [copy]);
  }

  return { request, reset };
}
