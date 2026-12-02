/* Background motif: the Farey tessellation and its Ford horocycles, drawn in
   the Lorentz model of the hyperbolic plane.

   The hyperboloid x0^2 - x1^2 - x2^2 = 1 (x0 > 0), with the Minkowski product
   <x, y> = x0 y0 - x1 y1 - x2 y2. The cusps of the Farey tessellation are null
   vectors L; scaled so that two Farey neighbours have <L, L'> = 2, the Ford
   horocycles are {x : <x, L> = 1} and neighbours' horocycles are tangent.
   Reflecting in the edge AB takes the opposite cusp O to 2(A + B) - O, Farey's
   mediant on the light cone. The edge AB is the hyperbola (e^s A + e^-s B) / 2,
   each horocycle a parabola: every curve here is a conic.

   The hyperboloid is projected from the point (c, 0, 0) of its axis (c = -1
   would be the Poincaré disk, c -> -infinity the Gans plane), with c chosen
   so that the boundary circle sits just outside the screen. A slow drift and
   the pointer move it by a Lorentz boost and a turn. The pointer only adds a
   small lean to the drift, through two smoothing stages, so the picture
   starts and stops moving gently. */
(function () {
    'use strict';

    const TAU = Math.PI * 2;
    const DEPTH = 7;          // levels of the Farey tessellation
    const LEVELS = 5;         // horocycles per cusp
    const SPACING = 0.7;      // hyperbolic distance between them
    const SAMPLES = 81;       // points per curve
    const T0 = 40;            // seconds: the still frame shown with reduced motion
    const LEAN = 0.15;        // how far the picture leans towards the pointer
    const FOLLOW = 0.6;       // seconds: time constant of each of the two smoothing stages

    // ------------------------------------------------------------ the curves
    const curves = (() => {
        const h0 = Math.sqrt(3) / 2;
        // an ideal triangle, corners at the cube roots of unity, <,> = 2 pairwise
        const start = [0, 1, 2].map(k => {
            const a = Math.PI / 2 + k * TAU / 3;
            return [1 / h0, Math.cos(a) / h0, Math.sin(a) / h0];
        });
        const cusps = start.slice(), edges = [];
        const grow = (A, B, O, depth) => {
            edges.push([A, B, depth]);
            if (depth === DEPTH) return;
            const G = [0, 1, 2].map(j => 2 * (A[j] + B[j]) - O[j]);
            cusps.push(G);
            grow(A, G, B, depth + 1);
            grow(G, B, A, depth + 1);
        };
        grow(start[0], start[1], start[2], 0);
        grow(start[1], start[2], start[0], 0);
        grow(start[2], start[0], start[1], 0);

        // geodesics, in three groups by depth (faint to strong)
        const geodesics = edges.map(([A, B, depth]) => {
            const pts = new Float64Array(3 * SAMPLES);
            for (let i = 0; i < SAMPLES; i++) {
                const s = -6 + 12 * i / (SAMPLES - 1), a = Math.exp(s) / 2, b = Math.exp(-s) / 2;
                for (let j = 0; j < 3; j++) pts[3 * i + j] = a * A[j] + b * B[j];
            }
            // unit spacelike normal n of the plane through A and B: J (A x B), J = diag(1, -1, -1)
            const n = [A[1] * B[2] - A[2] * B[1], -(A[2] * B[0] - A[0] * B[2]), -(A[0] * B[1] - A[1] * B[0])];
            const nn = Math.sqrt(-(n[0] * n[0] - n[1] * n[1] - n[2] * n[2]));
            return { pts, group: depth <= 1 ? 2 : (depth <= 3 ? 1 : 0), normal: n.map(v => v / nn) };
        });

        // horocycles <x, L> = h: h m + (1 + t^2) / (2h) L + t e, with m null,
        // <L, m> = 1, and e a unit spacelike vector orthogonal to both
        const horocycles = [];
        for (const L of cusps) {
            const lam = L[0], ca = L[1] / lam, sa = L[2] / lam;
            const m = [1 / (2 * lam), -ca / (2 * lam), -sa / (2 * lam)], e = [0, -sa, ca];
            for (let k = 0; k < LEVELS; k++) {
                const h = Math.exp(-SPACING * k), pts = new Float64Array(3 * SAMPLES);
                for (let i = 0; i < SAMPLES; i++) {
                    const t = Math.sinh(-4 + 8 * i / (SAMPLES - 1)), q = (1 + t * t) / (2 * h);
                    for (let j = 0; j < 3; j++) pts[3 * i + j] = h * m[j] + q * L[j] + t * e[j];
                }
                horocycles.push({ pts, group: k, cusp: L, h });
            }
        }
        return { geodesics, horocycles };
    })();

    const HORO_STYLE = { alpha: [0.5, 0.4, 0.32, 0.25, 0.18], width: [1.5, 1.25, 1.2, 1.1, 1.1] };
    const GEO_STYLE = { alpha: [0.24, 0.36, 0.55], width: [1.1, 1.25, 1.6] };

    // ---------------------------------------------------------------- canvas
    const canvas = document.createElement('canvas');
    canvas.setAttribute('aria-hidden', 'true');
    canvas.style.cssText = 'position:fixed;inset:0;width:100vw;height:100vh;z-index:-1;pointer-events:none;';
    document.body.prepend(canvas);
    const ctx = canvas.getContext('2d');

    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
    const pointer = { x: 0, y: 0, active: false };
    // the lean, smoothed twice: (x1, y1) follows the pointer, (x, y) follows (x1, y1)
    const lean = { x1: 0, y1: 0, x: 0, y: 0 };
    let W = 0, H = 0, colHalf = 440, raf = 0, last = 0, colors = null;

    function readColors() {
        const css = getComputedStyle(document.documentElement);
        const get = (name, fallback) => css.getPropertyValue(name).trim() || fallback;
        colors = { horocycles: get('--fire', '#FF4F00'), geodesics: get('--water', '#00b0ff') };
    }

    function resize() {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        W = window.innerWidth; H = window.innerHeight;
        // half the width kept clear for the text: the content column plus 40px
        const col = document.querySelector('.content');
        colHalf = col ? col.getBoundingClientRect().width / 2 + 40 : 440;
        canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.lineJoin = 'round'; ctx.lineCap = 'round';
    }

    // Polylines through project(x0, x1, x2, out) -> screen point, skipping
    // segments wholly beyond one side of the screen.
    function strokeCurves(list, project, color, style, visible) {
        const out = [0, 0], m = 40;
        const side = (x, y) => (x < -m ? 1 : 0) | (x > W + m ? 2 : 0) | (y < -m ? 4 : 0) | (y > H + m ? 8 : 0);
        for (let g = 0; g < style.alpha.length; g++) {
            ctx.beginPath();
            for (const C of list) {
                if (C.group !== g || !visible(C)) continue;
                let pen = false, px = 0, py = 0, ps = 0;
                for (let i = 0; i < C.pts.length; i += 3) {
                    project(C.pts[i], C.pts[i + 1], C.pts[i + 2], out);
                    if (!(Math.abs(out[0]) < 1e5 && Math.abs(out[1]) < 1e5)) { pen = false; continue; }
                    const sd = side(out[0], out[1]);
                    if (pen && (sd & ps) === 0) { ctx.moveTo(px, py); ctx.lineTo(out[0], out[1]); }
                    pen = true; px = out[0]; py = out[1]; ps = sd;
                }
            }
            ctx.strokeStyle = color; ctx.globalAlpha = style.alpha[g]; ctx.lineWidth = style.width[g];
            ctx.stroke();
        }
    }

    // Clear the drawing where the text column is: faint lines moving behind
    // the text make the letters look tilted. Phones keep a trace of it.
    function maskColumn() {
        ctx.globalCompositeOperation = 'destination-out';
        ctx.globalAlpha = 1;
        if (W < 600) {
            ctx.fillStyle = 'rgba(0,0,0,0.9)';
            ctx.fillRect(0, 0, W, H);
        } else {
            const half = Math.min(colHalf, W / 2), ramp = 90;
            const x0 = W / 2 - half - ramp, x1 = W / 2 + half + ramp, f = ramp / (x1 - x0);
            const grad = ctx.createLinearGradient(x0, 0, x1, 0);
            grad.addColorStop(0, 'rgba(0,0,0,0)');
            grad.addColorStop(f, 'rgba(0,0,0,1)');
            grad.addColorStop(1 - f, 'rgba(0,0,0,1)');
            grad.addColorStop(1, 'rgba(0,0,0,0)');
            ctx.fillStyle = grad;
            ctx.fillRect(x0, 0, x1 - x0, H);
        }
        ctx.globalCompositeOperation = 'source-over';
    }

    function render(t) {
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        const dpr = canvas.width / W;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

        // the viewpoint: centre drawn at scale R / 2, boundary just off screen
        const ox = W / 2, oy = H / 2, half = 0.5 * Math.hypot(W, H);
        const margin = Math.max(W / 2 - colHalf, 0);
        const R = Math.max(W / 2 - 0.45 * margin, 0.5 * Math.min(W, H));
        const scale = 1.03 * half, c = 1 - 2 * scale / R;

        // drift plus the lean towards the pointer: the boost that takes the
        // centre to the point a of the Poincaré disk, then a turn
        const ax = 0.28 * Math.cos(0.04 * t) + lean.x, ay = 0.22 * Math.sin(0.03 * t) + lean.y;
        const an = Math.min(Math.hypot(ax, ay), 0.9);
        const eta = 2 * Math.atanh(an), ch = Math.cosh(eta), sh = Math.sinh(eta);
        const ux = an > 1e-9 ? ax / Math.hypot(ax, ay) : 1, uy = an > 1e-9 ? ay / Math.hypot(ax, ay) : 0;
        const phi = 0.012 * t, cs = Math.cos(phi), sn = Math.sin(phi);

        const project = (x0, x1, x2, out) => {
            const par = ux * x1 + uy * x2;
            const y0 = ch * x0 + sh * par, dpar = sh * x0 + ch * par - par;
            const y1 = x1 + dpar * ux, y2 = x2 + dpar * uy, d = y0 - c;
            out[0] = ox + scale * (y1 * cs - y2 * sn) / d;
            out[1] = oy + scale * (y1 * sn + y2 * cs) / d;
        };
        // What reaches the screen lies within hyperbolic distance rMax of P,
        // the point drawn at the centre: the screen corner is at 1 / 1.03 of
        // the boundary, so rMax solves sinh r / (cosh r - c) = 1 / 1.03.
        let lo = 0, hi = 30;
        for (let i = 0; i < 60; i++) {
            const r = (lo + hi) / 2;
            if (Math.sinh(r) / (Math.cosh(r) - c) < 1 / 1.03) lo = r; else hi = r;
        }
        const rMax = lo + 0.5;
        const P = [ch, -sh * ux, -sh * uy];
        const ip = (v) => P[0] * v[0] - P[1] * v[1] - P[2] * v[2];
        const eMax = Math.exp(rMax), sMax = Math.sinh(rMax);
        // a horocycle <x, L> = h is at distance log(<P, L> / h) from P;
        // a geodesic at distance d with sinh d = |<P, n>|
        strokeCurves(curves.horocycles, project, colors.horocycles, HORO_STYLE, C => ip(C.cusp) < C.h * eMax);
        strokeCurves(curves.geodesics, project, colors.geodesics, GEO_STYLE, C => Math.abs(ip(C.normal)) < sMax);
        ctx.globalAlpha = 1;
        maskColumn();
    }

    // Move the lean towards its target, by time rather than by frame.
    function ease(dt) {
        const half = 0.5 * Math.hypot(W, H), k = 1 - Math.exp(-dt / FOLLOW);
        const tx = pointer.active ? LEAN * (pointer.x - W / 2) / half : 0;
        const ty = pointer.active ? LEAN * (pointer.y - H / 2) / half : 0;
        lean.x1 += (tx - lean.x1) * k; lean.y1 += (ty - lean.y1) * k;
        lean.x += (lean.x1 - lean.x) * k; lean.y += (lean.y1 - lean.y) * k;
    }

    function frame(ts) {
        raf = requestAnimationFrame(frame);
        if (ts - last < 1000 / 30 - 4) return;
        const dt = Math.min((ts - last) / 1000, 0.1);
        last = ts;
        ease(dt);
        render(T0 + ts / 1000);
    }

    function restart() {
        cancelAnimationFrame(raf); raf = 0;
        if (reduce.matches || document.hidden) render(T0);
        else raf = requestAnimationFrame(frame);
    }

    window.addEventListener('pointermove', (e) => {
        pointer.x = e.clientX; pointer.y = e.clientY; pointer.active = true;
    }, { passive: true });
    document.documentElement.addEventListener('pointerleave', () => { pointer.active = false; });
    window.addEventListener('resize', () => { resize(); restart(); }, { passive: true });
    document.addEventListener('visibilitychange', restart);
    reduce.addEventListener('change', restart);
    // the theme toggle changes data-theme: take the new colours
    new MutationObserver(() => { readColors(); restart(); })
        .observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

    readColors();
    resize();
    restart();
})();
