export function mountToolbar({ showNotice, redraw, opened }) {
  const $ = (id) => document.getElementById(id);
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  function setSettings(open, restoreFocus = false) {
    if ($('settings').hidden !== open) return;
    $('settings').hidden = !open;
    document.body.classList.toggle('editing', open);
    $('settingsToggle').setAttribute('aria-expanded', String(open));
    if (open) opened();
    if (restoreFocus) {
      const target = open ? document.querySelector('.panel-heading h1') : $('settingsToggle');
      target.focus({ preventScroll: true });
    }
    if (reducedMotion.matches) redraw();
  }
  // Only redraw when the panel finishes moving. The print can be at rest.
  document.querySelector('.picture').addEventListener('transitionend', (event) => {
    if (event.target === event.currentTarget) redraw();
  });
  // Reveal the section without moving the page. Put its heading back where
  // it was when the user folds it up again.
  for (const group of document.querySelectorAll('.tray-group')) {
    const panel = group.parentElement;
    let previousTop = 0;
    group.addEventListener('toggle', () => {
      if ($('settings').hidden) return;
      if (group.open) {
        previousTop = panel.scrollTop;
        const box = group.getBoundingClientRect();
        const viewport = panel.getBoundingClientRect();
        const delta = Math.min(box.top - viewport.top, box.bottom - viewport.bottom);
        if (delta <= 0) return;
        panel.scrollTo({
          top: previousTop + delta,
          behavior: reducedMotion.matches ? 'instant' : 'smooth',
        });
      } else {
        panel.scrollTop = previousTop;
      }
    });
  }
  for (const tool of document.querySelectorAll('.toolbar .tool')) {
    tool.addEventListener('pointerenter', () => tool.classList.remove('tip-dismissed'));
    tool.addEventListener('focus', () => tool.classList.remove('tip-dismissed'));
    tool.addEventListener('click', (event) => {
      tool.classList.add('tip-dismissed');
      // Space should still pause the source after a pointer click on Camera.
      if (event.detail && document.activeElement === tool) tool.blur();
    });
  }
  $('settingsToggle').addEventListener('click', () => setSettings($('settings').hidden));
  $('closeSettings').addEventListener('click', () => setSettings(false, true));
  document.addEventListener('pointerdown', (event) => {
    if (!event.target.closest('.corner, .caption, #frameTools, #output')) setSettings(false);
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
      if (!$('settings').hidden) setSettings(false, true);
      document
        .querySelectorAll('.tool:hover, .tool:focus-visible')
        .forEach((tool) => tool.classList.add('tip-dismissed'));
      showNotice('');
      return;
    }
    if (
      event.defaultPrevented ||
      event.ctrlKey ||
      event.metaKey ||
      event.altKey ||
      event.repeat ||
      event.target.closest('input,select,textarea,[contenteditable]') ||
      (event.code === 'Space' && event.target.closest('button,summary,a'))
    )
      return;
    if (event.code === 'Space' && !$('pause').hidden) {
      event.preventDefault();
      $('pause').click();
    }
    if (event.key.toLowerCase() === 'c') $('camera').click();
    if (event.key.toLowerCase() === 's') setSettings($('settings').hidden, true);
    if (event.key.toLowerCase() === 'o') $('file').click();
  });
  $('sourceHint').addEventListener('click', () => showNotice(''));
}
