// View coordinates are measured in units of the original picture width.
// The camera is upstream of image capture. There is no camera state in the worker.
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
export const homeView = () => [0, 0, 1, 0, 0, 0];

function bounded(v, spatial) {
  const bx = spatial ? 0.52 : 0.5 * (1 - 1 / v[2]);
  const by = spatial ? 0.43 : 0.75 * bx;
  v[3] = clamp(v[3], -bx, bx);
  v[4] = clamp(v[4], -by, by);
  v[5] = clamp(v[5], -0.4, 0.4);
}
export function panBy(v, x, y, spatial) {
  const [a, b, k] = v;
  v[3] += (Math.cos(a) * x - Math.sin(a) * Math.sin(b) * y) / k;
  v[4] += (Math.cos(b) * y) / k;
  v[5] -= (Math.sin(a) * x + Math.cos(a) * Math.sin(b) * y) / k;
  bounded(v, spatial);
}
export function zoomAt(v, factor, x, y, scene) {
  const old = v[2];
  v[2] = scene ? clamp(old * factor, 0.65, scene.maxZoom ?? 24) : clamp(old * factor, 1, 7);
  const delta = v[2] / old - 1;
  panBy(v, x * delta, y * delta, !!scene);
}

// Interpolate the visible width and the center together. Snapping just one
// coordinate early can move the feature under the pointer by a whole dot.
export function approach(view, goal, blend) {
  const close = goal.every((v, i) => {
    const error = i === 2 ? v / view[i] - 1 : (v - view[i]) * goal[2];
    return Math.abs(error) < 0.00008;
  });
  if (blend >= 1 || close) return goal.slice();
  const next = view.map((v, i) => v + (goal[i] - v) * blend);
  next[2] = 1 / ((1 - blend) / view[2] + blend / goal[2]);
  return next;
}

// Keep a small turn from sweeping an entire close-up out of the frame.
const turnScale = (zoom) => Math.min(1 / Math.sqrt(zoom), 2.6 / zoom);
export function crop(v, w, h, mirror = false) {
  const sw = Math.min(w, (h * 4) / 3),
    sh = 0.75 * sw;
  return [
    (w - sw / v[2]) * 0.5 + (mirror ? -1 : 1) * sw * v[3],
    (h - sh / v[2]) * 0.5 - sw * v[4],
    sw / v[2],
    sh / v[2],
  ];
}

export function framing(canvas, invalidate) {
  const $ = (id) => document.getElementById(id);
  const bar = $('frameTools'),
    turn = $('turn');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let view = homeView(),
    goal = homeView(),
    scene = null,
    spinning = false,
    until = 0;
  let transition,
    fade,
    pan = false;
  const pointers = new Map();
  function reveal() {
    bar.classList.add('visible');
    clearTimeout(fade);
    fade = setTimeout(() => bar.classList.remove('visible'), 2100);
  }
  function spin(value) {
    spinning = value && !!scene;
    turn.setAttribute('aria-pressed', String(spinning));
    turn.title = spinning ? 'Stop turning · R' : 'Turntable · R';
    bar.classList.toggle('turning', spinning);
  }
  function detach() {
    if (transition) goal = view.slice();
    transition = null;
    spin(false);
    until = performance.now() + 105;
    reveal();
  }
  function returnHome() {
    spin(false);
    goal = homeView();
    // Take the shortest path back, even after several full turns.
    view[0] -= 2 * Math.PI * Math.round(view[0] / (2 * Math.PI));
    transition = { start: performance.now(), from: view.slice() };
    reveal();
  }
  function toggleTurn() {
    const on = !spinning;
    detach();
    spin(on);
  }
  function point(e) {
    const r = canvas.getBoundingClientRect();
    return [(e.clientX - r.left) / r.width - 0.5, (r.top + 0.5 * r.height - e.clientY) / r.width];
  }
  function zoom(factor, x = 0, y = 0) {
    detach();
    zoomAt(goal, factor, x, y, scene);
  }
  function orbit(x, y) {
    const scale = turnScale(goal[2]);
    goal[0] -= x * 4.2 * scale;
    goal[1] = clamp(goal[1] - y * 3.6 * scale, -1.25, 1.25);
  }
  canvas.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      const scale = e.deltaMode === 1 ? 14 : e.deltaMode === 2 ? 110 : 1;
      zoom(
        Math.exp(-clamp(e.deltaY * scale, -150, 150) * (e.ctrlKey ? 0.009 : 0.0026)),
        ...point(e)
      );
    },
    { passive: false }
  );
  canvas.onpointerdown = (e) => {
    if (e.button > 2) return;
    if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, point(e));
    pan = e.shiftKey || e.button !== 0;
    canvas.classList.add('moving');
    reveal();
  };
  canvas.oncontextmenu = (e) => e.preventDefault();
  canvas.onpointermove = (e) => {
    if (!pointers.has(e.pointerId)) {
      reveal();
      return;
    }
    const [x, y] = point(e),
      [a, b] = pointers.get(e.pointerId);
    pointers.set(e.pointerId, [x, y]);
    if (Math.hypot(x - a, y - b) < 1e-6) return;
    detach();
    if (pointers.size >= 2) {
      const [u, v] = [...pointers.entries()].find(([id]) => id !== e.pointerId)[1];
      const ratio = Math.hypot(x - u, y - v) / Math.max(0.001, Math.hypot(a - u, b - v));
      zoomAt(goal, ratio, (a + u) * 0.5, (b + v) * 0.5, scene);
      panBy(goal, (a - x) * 0.5, (b - y) * 0.5, !!scene);
    } else if (pan || !scene || e.shiftKey) panBy(goal, a - x, b - y, !!scene);
    else orbit(x - a, y - b);
  };
  canvas.onpointerup =
    canvas.onpointercancel =
    canvas.onlostpointercapture =
      (e) => {
        pointers.delete(e.pointerId);
        if (!pointers.size) canvas.classList.remove('moving');
      };
  canvas.ondblclick = (e) => {
    if (view[2] > 1.6 || Math.abs(Math.sin(view[0] * 0.5)) > 0.01 || Math.abs(view[1]) > 0.02)
      returnHome();
    else zoom(2.5, ...point(e));
  };
  $('closer').onclick = () => zoom(1.32);
  $('farther').onclick = () => zoom(1 / 1.32);
  $('homeView').onclick = returnHome;
  turn.onclick = toggleTurn;
  document.addEventListener('keydown', (e) => {
    if (
      e.defaultPrevented ||
      e.ctrlKey ||
      e.altKey ||
      e.metaKey ||
      e.target.closest('input,select,textarea,summary,[contenteditable]')
    )
      return;
    if (e.key === 'Home') returnHome();
    else if (e.key === '+' || e.key === '=') zoom(1.25);
    else if (e.key === '-') zoom(0.8);
    else if (scene && e.key.toLowerCase() === 'r' && !e.repeat) toggleTurn();
    else if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) {
      detach();
      const x = e.key === 'ArrowLeft' ? 0.036 : e.key === 'ArrowRight' ? -0.036 : 0;
      const y = e.key === 'ArrowUp' ? -0.036 : e.key === 'ArrowDown' ? 0.036 : 0;
      if (e.shiftKey || !scene) panBy(goal, -x, y, !!scene);
      else orbit(x, y);
    } else return;
    e.preventDefault();
  });
  let moving = false;
  return {
    get view() {
      return view;
    },
    get moving() {
      return moving;
    },
    get spinning() {
      return spinning;
    },
    stop() {
      spin(false);
    },
    reset(entry) {
      scene = entry;
      spin(false);
      transition = null;
      until = 0;
      moving = false;
      view = homeView();
      goal = view.slice();
      pointers.clear();
      bar.classList.remove('visible');
      canvas.classList.remove('moving');
      turn.hidden = !scene;
      $('magnification').textContent = '1×';
      $('viewHelp').textContent = scene
        ? 'Drag to turn · Scroll to zoom · Shift-drag to pan · Home to reset'
        : 'Scroll to zoom · Drag to pan · Home to reset';
    },
    advance(now, delta) {
      const active = !!transition || spinning || goal.some((v, i) => v !== view[i]);
      if (spinning) goal[0] += 0.00025 * delta * turnScale(goal[2]);
      if (transition) {
        const t = reduced.matches ? 1 : clamp((now - transition.start) / 640, 0, 1);
        const from = transition.from;
        const u = t * t * t * (10 + t * (6 * t - 15));
        // Cross each octave in turn on the way home from a deep zoom.
        const zoom = from[2];
        const blend = zoom > 1 ? (zoom ** u - 1) / (zoom - 1) : u;
        view = approach(from, goal, blend);
        if (t === 1) transition = null;
      } else if (active) {
        const blend = reduced.matches || spinning ? 1 : 1 - Math.exp(-delta / 52);
        view = approach(view, goal, blend);
      }
      const was = moving;
      moving = spinning || !!transition || now < until || goal.some((v, i) => v !== view[i]);
      if (active || was !== moving) {
        const zoom = view[2];
        const s =
          zoom >= 1e6
            ? +(zoom / 1e6).toPrecision(3) + 'M×'
            : +zoom.toFixed(zoom < 100 ? 1 : 0) + '×';
        if ($('magnification').textContent !== s) $('magnification').textContent = s;
        invalidate();
      }
    },
  };
}
