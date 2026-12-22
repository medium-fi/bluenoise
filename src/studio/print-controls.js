import { svgPrint, pngPrint, printName } from '../print/print-export.js';

export function mountPrintControls({ snapshot, showNotice }) {
  const $ = (id) => document.getElementById(id);
  let ready = false;
  let saving = false;

  function setReady(next) {
    if (next === ready) return;
    ready = next;
    updateExport();
  }

  function updateExport() {
    $('save').disabled = $('saveSvg').disabled = !ready || saving;
    $('save').setAttribute('aria-busy', String(saving));
  }
  async function savePrint(format) {
    if (saving || !ready) return;
    saving = true;
    updateExport();
    try {
      const { name, args } = snapshot();
      const filename = printName(name, format);
      const blob =
        format === 'png'
          ? await pngPrint(...args)
          : new Blob([svgPrint(...args)], { type: 'image/svg+xml' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
    } catch (error) {
      console.error(error);
      showNotice(
        format === 'png' ? 'Could not save the PNG. Try SVG.' : 'Could not save the SVG. Try PNG.'
      );
    } finally {
      saving = false;
      updateExport();
    }
  }
  $('saveSvg').addEventListener('click', () => savePrint('svg'));
  $('save').addEventListener('click', () => savePrint('png'));

  return setReady;
}
