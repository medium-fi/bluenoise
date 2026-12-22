import { presetsFor, readSavedPresets, sameLook } from './studio-look.js';

const storageKey = 'bluenoise.studio.presets';

export function mountPresets({ readSource, readLook, applyLook, notice }) {
  const el = (id) => document.getElementById(id);
  const picker = el('preset'),
    editor = el('presetEditor'),
    name = el('presetName');
  let saved = [],
    selected = 'paper',
    inactive = 'paper',
    onCamera = false,
    available = true;
  try {
    saved = readSavedPresets(localStorage.getItem(storageKey));
  } catch {
    available = false;
  }
  function entries() {
    return [...presetsFor(readSource()), ...saved];
  }
  function refresh() {
    // An edited look still belongs to the preset it started from. Keep its
    // label and Update action with that source when switching the camera.
    const camera = readSource() === 'camera';
    if (camera !== onCamera) {
      [selected, inactive] = [inactive, selected];
      onCamera = camera;
      close();
    }
    const look = readLook(),
      options = entries();
    const original = options.find((p) => p.id === selected);
    const match =
      original && sameLook(original.look, look)
        ? original
        : options.find((p) => sameLook(p.look, look));
    if (match) selected = match.id;
    picker.options[0].hidden = !!match;
    picker.value = match?.id ?? '';
    picker.options[0].text = original ? original.name + ' · edited' : 'Custom';
    const editable = saved.some((p) => p.id === selected);
    el('updatePreset').hidden = !editable;
    el('deletePreset').hidden = !editable;
  }
  function rebuild() {
    picker.replaceChildren(
      new Option('Custom', ''),
      ...entries().map((p) => new Option(p.name, p.id))
    );
    picker.options[0].disabled = true;
    refresh();
  }
  function close() {
    editor.hidden = true;
    el('managePresets').setAttribute('aria-expanded', 'false');
  }
  function commit(next, id) {
    try {
      localStorage.setItem(storageKey, JSON.stringify({ version: 1, presets: next }));
    } catch {
      notice('Could not save presets in this browser.');
      return;
    }
    saved = next;
    selected = id;
    close();
    rebuild();
    picker.focus();
  }
  picker.addEventListener('change', () => {
    const p = entries().find((p) => p.id === picker.value);
    if (p) {
      selected = p.id;
      close();
      applyLook(p.look);
      refresh();
    }
  });
  el('managePresets').addEventListener('click', () => {
    if (!editor.hidden) {
      close();
      return;
    }
    editor.hidden = false;
    el('managePresets').setAttribute('aria-expanded', 'true');
    name.value = saved.find((p) => p.id === selected)?.name ?? '';
    name.setCustomValidity('');
    name.focus();
    name.select();
  });
  editor.addEventListener('submit', (event) => {
    event.preventDefault();
    const update = event.submitter === el('updatePreset');
    const title = name.value.trim();
    if (
      !title ||
      entries().some(
        (p) => p.name.toLowerCase() === title.toLowerCase() && !(update && p.id === selected)
      )
    ) {
      name.setCustomValidity(title ? 'Choose a different name.' : 'Enter a name.');
      name.reportValidity();
      return;
    }
    const preset = {
      id: update ? selected : 'user-' + (crypto.randomUUID?.() ?? Date.now().toString(36)),
      name: title,
      look: readLook(),
    };
    commit(
      update ? saved.map((p) => (p.id === selected ? preset : p)) : [...saved, preset],
      preset.id
    );
  });
  name.addEventListener('input', () => name.setCustomValidity(''));
  // Duplicate-name validation depends on which action the user chooses.
  editor.addEventListener('click', () => name.setCustomValidity(''));
  el('deletePreset').addEventListener('click', () => {
    const current = saved.find((p) => p.id === selected);
    if (current && confirm('Delete “' + current.name + '” from this browser?'))
      commit(
        saved.filter((p) => p !== current),
        null
      );
  });
  if (!available) {
    el('managePresets').disabled = true;
    el('managePresets').title = 'Preset storage is unavailable in this browser.';
  }
  window.addEventListener('storage', (event) => {
    if (event.key === storageKey || event.key === null) {
      saved = readSavedPresets(event.newValue);
      close();
      rebuild();
    }
  });
  rebuild();
  return refresh;
}
