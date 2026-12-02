/* PROTOTYPE (branch "redesign"): background motifs and colour palettes to
   choose from. Not for main as is: once one wins, rewrite it as js/motif.js.

   ?motif=none|q|p|m (the other letters, a to o, still work)     ?palette=actual|equilibrada|terrosa
   Left/right arrows change the motif, P changes the palette.
   The choice is kept when following links between pages. */
(function () {
    'use strict';

    // ---------------------------------------------------------------- palettes
    // Each colour: [line, ink, tint]. Line for drawings, ink for text on the
    // page background (contrast >= 4.5 on white), tint for pale backgrounds.
    const PALETTES = {
        actual: {
            // today's colours for drawings, the balanced palette's inks for text
            label: 'actual',
            light: { fire: ['#FF4F00', '#d54004', '#ffebe5'], water: ['#00b0ff', '#047bb3', '#e3f3fe'], plant: ['#228B22', '#1a871c', '#e7f5e6'] },
            dark: { fire: ['#FF4F00', '#ff754c', '#3f271f'], water: ['#00b0ff', '#43afef', '#1a3140'], plant: ['#228B22', '#65bc61', '#223320'] }
        },
        equilibrada: {
            label: 'equilibrada',
            light: { fire: ['#f35726', '#d54004', '#feece6'], water: ['#049ce2', '#047bb3', '#e3f3fe'], plant: ['#47ab44', '#1a871c', '#e7f5e6'] },
            dark: { fire: ['#ff754c', '#ff754c', '#3f271f'], water: ['#43afef', '#43afef', '#1a3140'], plant: ['#65bc61', '#65bc61', '#223321'] }
        },
        terrosa: {
            label: 'terrosa',
            light: { fire: ['#c66843', '#b75b35', '#ffece4'], water: ['#4091af', '#297e9b', '#dff4fd'], plant: ['#6e925a', '#5a7d46', '#e9f4e4'] },
            dark: { fire: ['#e28b69', '#e28b69', '#3f271e'], water: ['#69b0cb', '#69b0cb', '#15323d'], plant: ['#8fb07d', '#8fb07d', '#25321e'] }
        }
    };
    const ELEMENTS = ['fire', 'water', 'plant'];

    function paletteCss(p) {
        const block = (t) => ELEMENTS.map(e =>
            `--${e}: ${t[e][0]}; --${e}-ink: ${t[e][1]}; --${e}-tint: ${t[e][2]};`).join(' ') +
            ' --highlight-first: var(--plant-ink); --highlight-second: var(--fire-ink);' +
            ' --highlight-third: var(--water-ink); --accent: var(--fire-ink); --accent-tint: var(--fire-tint);';
        return `:root { ${block(p.light)} }\n[data-theme="dark"] { ${block(p.dark)} }`;
    }

    // ------------------------------------------------------------ shared maths
    const TAU = Math.PI * 2;

    // Disk of the hyperbolic motifs: centred on the page, its boundary inside
    // the side margins, so they show where the geometry crowds.
    function diskFrame(W, H) {
        const margin = Math.max((W - 880) / 2, 0);
        return { ox: W / 2, oy: H / 2, R: Math.max(W / 2 - 0.45 * margin, 0.5 * Math.min(W, H)) };
    }

    // Disk automorphism z -> e^{i phi} (z + a) / (1 + conj(a) z): it moves the
    // origin to a and maps geodesics to geodesics.
    function mobius(x, y, ax, ay, c, s, out) {
        const nx = x + ax, ny = y + ay;
        const dx = 1 + (ax * x + ay * y), dy = ax * y - ay * x;
        const d2 = dx * dx + dy * dy;
        const qx = (nx * dx + ny * dy) / d2, qy = (ny * dx - nx * dy) / d2;
        out[0] = qx * c - qy * s;
        out[1] = qx * s + qy * c;
    }

    // Adds to the current path the geodesic between u and v (disk points,
    // inside or on the unit circle): the arc of the circle through both that
    // meets the unit circle at right angles.
    function geodesic(ctx, F, ux, uy, vx, vy) {
        const sx = F.ox + F.R * ux, sy = F.oy + F.R * uy;
        const ex = F.ox + F.R * vx, ey = F.oy + F.R * vy;
        const cross = ux * vy - uy * vx;
        ctx.moveTo(sx, sy);
        if (Math.abs(cross) < 1e-7) { ctx.lineTo(ex, ey); return; }
        const bu = (ux * ux + uy * uy + 1) / 2, bv = (vx * vx + vy * vy + 1) / 2;
        const cx = (bu * vy - bv * uy) / cross, cy = (ux * bv - vx * bu) / cross;
        const r = Math.sqrt(Math.max(cx * cx + cy * cy - 1, 0));
        if (r > 400) { ctx.lineTo(ex, ey); return; }
        const a1 = Math.atan2(uy - cy, ux - cx), a2 = Math.atan2(vy - cy, vx - cx);
        let d = a2 - a1;
        if (d > Math.PI) d -= TAU; else if (d < -Math.PI) d += TAU;
        ctx.arc(F.ox + F.R * cx, F.oy + F.R * cy, F.R * r, a1, a2, d < 0);
    }

    // Marching squares over a grid of values F (nx * ny, spacing g pixels).
    // Segments go to groups[groupOf(k, cell)] as flat x1,y1,x2,y2 lists.
    function contours(F, nx, ny, g, levels, groupOf, groups) {
        const px = [0, 0, 0, 0], py = [0, 0, 0, 0], on = [false, false, false, false];
        for (let j = 0; j < ny - 1; j++) {
            for (let i = 0; i < nx - 1; i++) {
                const c = j * nx + i;
                const v0 = F[c], v1 = F[c + 1], v2 = F[c + nx + 1], v3 = F[c + nx];
                const lo = Math.min(v0, v1, v2, v3), hi = Math.max(v0, v1, v2, v3);
                if (!(hi > levels[0]) || !(lo < levels[levels.length - 1])) continue;
                for (let k = 0; k < levels.length; k++) {
                    const L = levels[k];
                    if (L <= lo) continue;
                    if (L > hi) break;
                    const b0 = v0 > L, b1 = v1 > L, b2 = v2 > L, b3 = v3 > L;
                    // edges: top (0-1), right (1-2), bottom (3-2), left (0-3)
                    on[0] = b0 !== b1; on[1] = b1 !== b2; on[2] = b3 !== b2; on[3] = b0 !== b3;
                    if (on[0]) { px[0] = i + (L - v0) / (v1 - v0); py[0] = j; }
                    if (on[1]) { px[1] = i + 1; py[1] = j + (L - v1) / (v2 - v1); }
                    if (on[2]) { px[2] = i + (L - v3) / (v2 - v3); py[2] = j + 1; }
                    if (on[3]) { px[3] = i; py[3] = j + (L - v0) / (v3 - v0); }
                    const out = groups[groupOf(k, c)];
                    if (on[0] && on[1] && on[2] && on[3]) {
                        // saddle: the centre value decides which corners join
                        const centre = (v0 + v1 + v2 + v3) / 4 > L;
                        if (centre === b0) {
                            out.push(px[0] * g, py[0] * g, px[1] * g, py[1] * g, px[2] * g, py[2] * g, px[3] * g, py[3] * g);
                        } else {
                            out.push(px[0] * g, py[0] * g, px[3] * g, py[3] * g, px[1] * g, py[1] * g, px[2] * g, py[2] * g);
                        }
                    } else {
                        let first = -1;
                        for (let e = 0; e < 4; e++) {
                            if (!on[e]) continue;
                            if (first < 0) first = e;
                            else { out.push(px[first] * g, py[first] * g, px[e] * g, py[e] * g); break; }
                        }
                    }
                }
            }
        }
    }

    function strokeSegments(ctx, seg, color, alpha, width) {
        if (!seg.length) return;
        ctx.beginPath();
        for (let s = 0; s < seg.length; s += 4) {
            ctx.moveTo(seg[s], seg[s + 1]);
            ctx.lineTo(seg[s + 2], seg[s + 3]);
        }
        ctx.strokeStyle = color; ctx.globalAlpha = alpha; ctx.lineWidth = width;
        ctx.stroke();
    }

    // ------------------------------------------------------------------ motifs
    // Each motif: draw(ctx, W, H, t, pointer, colors); colors = [fire, water, plant].

    // a) Geodesics of the Farey tessellation, the ideal triangulation of the
    //    hyperbolic plane, carried by a slow disk automorphism that leans
    //    towards the pointer.
    const farey = (() => {
        const ang = (p, q) => q === 0 ? 0 : Math.atan2(-2 * p / q, (p / q) * (p / q) - 1);
        const edges = [[ang(1, 0), ang(0, 1), 0]];
        const DEPTH = 9;
        (function rec(a, b, c, d, k) {
            const m = a + c, n = b + d;
            edges.push([ang(a, b), ang(m, n), k], [ang(m, n), ang(c, d), k]);
            if (k < DEPTH) { rec(a, b, m, n, k + 1); rec(m, n, c, d, k + 1); }
        })(0, 1, 1, 0, 1);
        (function rec(a, b, c, d, k) {
            const m = a + c, n = b + d;
            edges.push([ang(a, b), ang(m, n), k], [ang(m, n), ang(c, d), k]);
            if (k < DEPTH) { rec(a, b, m, n, k + 1); rec(m, n, c, d, k + 1); }
        })(-1, 0, 0, 1, 1);
        return edges;
    })();

    function drawGeodesics(ctx, W, H, t, P, colors) {
        const F = diskFrame(W, H);
        let ax = 0.28 * Math.cos(0.05 * t), ay = 0.22 * Math.sin(0.037 * t);
        ax += (0.45 * P.dx - ax) * P.strength; ay += (0.45 * P.dy - ay) * P.strength;
        const phi = 0.015 * t, c = Math.cos(phi), s = Math.sin(phi);
        const u = [0, 0], v = [0, 0];
        for (let level = 0; level <= 9; level++) {
            ctx.beginPath();
            for (const e of farey) {
                if (e[2] !== level) continue;
                mobius(Math.cos(e[0]), Math.sin(e[0]), ax, ay, c, s, u);
                mobius(Math.cos(e[1]), Math.sin(e[1]), ax, ay, c, s, v);
                if (Math.hypot(u[0] - v[0], u[1] - v[1]) * F.R < 1.5) continue;
                geodesic(ctx, F, u[0], u[1], v[0], v[1]);
            }
            ctx.strokeStyle = colors[level % 3];
            ctx.globalAlpha = 0.28 + 0.5 * Math.pow(0.8, level);
            ctx.lineWidth = level < 3 ? 1.3 : 0.9;
            ctx.stroke();
        }
    }

    // b) The {7,3} tiling (heptagons, three at each vertex), turning slowly.
    const tiling = (() => {
        const p = 7, q = 3;
        const rho = Math.acosh(1 / (Math.tan(Math.PI / p) * Math.tan(Math.PI / q)));
        const r0 = Math.tanh(rho / 2);
        const key = (x, y) => Math.round(x * 1e6) + ',' + Math.round(y * 1e6);
        const vx = [], vy = [], vIndex = new Map();
        const vertex = (x, y) => {
            const k = key(x, y);
            if (!vIndex.has(k)) { vIndex.set(k, vx.length); vx.push(x); vy.push(y); }
            return vIndex.get(k);
        };
        const edges = [], edgeSeen = new Set();
        const first = [];
        for (let k = 0; k < p; k++) first.push([r0 * Math.cos(TAU * k / p + Math.PI / 2), r0 * Math.sin(TAU * k / p + Math.PI / 2)]);
        const tiles = [{ c: [0, 0], v: first, depth: 0 }];
        const seen = new Set([key(0, 0)]);
        for (let n = 0; n < tiles.length && tiles.length < 6000; n++) {
            const T = tiles[n];
            for (let k = 0; k < p; k++) {
                const a = T.v[k], b = T.v[(k + 1) % p];
                const ia = vertex(a[0], a[1]), ib = vertex(b[0], b[1]);
                const ek = ia < ib ? ia + ':' + ib : ib + ':' + ia;
                if (!edgeSeen.has(ek)) { edgeSeen.add(ek); edges.push(ia, ib, T.depth); }
                if (Math.hypot(T.c[0], T.c[1]) > 0.996) continue;
                // reflect the tile in the geodesic through a and b
                const cross = a[0] * b[1] - a[1] * b[0];
                let inv;
                if (Math.abs(cross) < 1e-9) {
                    // the geodesic is a diameter: an ordinary mirror line
                    const m = Math.hypot(a[0], a[1]) > Math.hypot(b[0], b[1]) ? a : b;
                    const n = Math.hypot(m[0], m[1]), ux = m[0] / n, uy = m[1] / n;
                    inv = (z) => {
                        const d = z[0] * ux + z[1] * uy;
                        return [2 * d * ux - z[0], 2 * d * uy - z[1]];
                    };
                } else {
                    const bu = (a[0] * a[0] + a[1] * a[1] + 1) / 2, bv = (b[0] * b[0] + b[1] * b[1] + 1) / 2;
                    const cx = (bu * b[1] - bv * a[1]) / cross, cy = (a[0] * bv - b[0] * bu) / cross;
                    const r2 = cx * cx + cy * cy - 1;
                    inv = (z) => {
                        const dx = z[0] - cx, dy = z[1] - cy, d2 = dx * dx + dy * dy;
                        return [cx + r2 * dx / d2, cy + r2 * dy / d2];
                    };
                }
                const c2 = inv(T.c), kc = key(c2[0], c2[1]);
                if (seen.has(kc)) continue;
                seen.add(kc);
                tiles.push({ c: c2, v: T.v.map(inv), depth: T.depth + 1 });
            }
        }
        return { vx: Float64Array.from(vx), vy: Float64Array.from(vy), edges };
    })();
    const tx = new Float64Array(tiling.vx.length), ty = new Float64Array(tiling.vy.length);

    function drawTiling(ctx, W, H, t, P, colors) {
        const F = diskFrame(W, H);
        let ax = 0, ay = 0;
        ax += (0.3 * P.dx - ax) * P.strength; ay += (0.3 * P.dy - ay) * P.strength;
        const phi = 0.02 * t, c = Math.cos(phi), s = Math.sin(phi);
        const out = [0, 0];
        for (let i = 0; i < tx.length; i++) {
            mobius(tiling.vx[i], tiling.vy[i], ax, ay, c, s, out);
            tx[i] = out[0]; ty[i] = out[1];
        }
        const E = tiling.edges;
        for (let g = 0; g < 3; g++) {
            ctx.beginPath();
            for (let e = 0; e < E.length; e += 3) {
                if (E[e + 2] % 3 !== g) continue;
                const a = E[e], b = E[e + 1];
                if (Math.hypot(tx[a] - tx[b], ty[a] - ty[b]) * F.R < 1.2) continue;
                geodesic(ctx, F, tx[a], ty[a], tx[b], ty[b]);
            }
            ctx.strokeStyle = colors[g];
            ctx.globalAlpha = 0.42;
            ctx.lineWidth = 0.8;
            ctx.stroke();
        }
    }

    // Grids shared by the two contour motifs
    const grid = { g: 6, nx: 0, ny: 0, F: null, S: null, groups: [] };
    function ensureGrid(W, H, g, nGroups) {
        const nx = Math.ceil(W / g) + 1, ny = Math.ceil(H / g) + 1;
        if (grid.nx !== nx || grid.ny !== ny || grid.g !== g) {
            grid.g = g; grid.nx = nx; grid.ny = ny;
            grid.F = new Float32Array(nx * ny); grid.S = new Uint8Array(nx * ny);
        }
        while (grid.groups.length < nGroups) grid.groups.push([]);
        for (const arr of grid.groups) arr.length = 0;
        return grid;
    }

    // c) Level lines of the hyperbolic distance to three wandering points,
    //    one per colour: hyperbolic circles, which in the disk are Euclidean
    //    circles that crowd towards the boundary. The fire point follows the
    //    pointer.
    function drawDistance(ctx, W, H, t, P, colors) {
        const F = diskFrame(W, H);
        const src = [
            [0.42 * Math.cos(0.06 * t + 0.3), 0.36 * Math.sin(0.045 * t + 1.1)],
            [0.46 * Math.cos(0.05 * t + 2.4), 0.40 * Math.sin(0.07 * t + 2.0)],
            [0.40 * Math.cos(0.04 * t + 4.4), 0.42 * Math.sin(0.055 * t + 4.0)]
        ];
        src[0][0] += (P.dx - src[0][0]) * P.strength * 0.9;
        src[0][1] += (P.dy - src[0][1]) * P.strength * 0.9;
        const n0 = Math.hypot(src[0][0], src[0][1]);
        if (n0 > 0.9) { src[0][0] *= 0.9 / n0; src[0][1] *= 0.9 / n0; }
        for (let n = 0; n < 3; n++) {
            const px = src[n][0], py = src[n][1], p2 = px * px + py * py;
            for (const strong of [false, true]) {
                ctx.beginPath();
                for (let k = 1; k < 80; k++) {
                    if ((k % 4 === 0) !== strong) continue;
                    // the circle of hyperbolic radius 0.35 k around p
                    const tt = Math.tanh(0.35 * k / 2), t2 = tt * tt, den = 1 - t2 * p2;
                    const cx = px * (1 - t2) / den, cy = py * (1 - t2) / den, r = tt * (1 - p2) / den;
                    if ((1 - Math.hypot(cx, cy) - r) * F.R < 2.5) break;
                    ctx.moveTo(F.ox + F.R * (cx + r), F.oy + F.R * cy);
                    ctx.arc(F.ox + F.R * cx, F.oy + F.R * cy, F.R * r, 0, TAU);
                }
                ctx.strokeStyle = colors[n];
                ctx.globalAlpha = strong ? 0.55 : 0.3;
                ctx.lineWidth = strong ? 1.2 : 0.8;
                ctx.stroke();
            }
        }
    }

    // d) Equipotential lines of a Julia set, z -> z^2 + c: the level lines of
    //    how fast each point escapes. They pile up on the fractal boundary,
    //    where the dynamics turns chaotic. c drifts slowly, and the pointer
    //    nudges it.
    const juliaLevels = []; for (let k = 0; k < 26; k++) juliaLevels.push(1.5 + k * 0.75);
    function drawJulia(ctx, W, H, t, P, colors) {
        const G = ensureGrid(W, H, 5, 6);
        const scale = 3.5 / Math.max(W, 1.6 * H);
        const theta = 2.25 + 0.012 * t;
        let cr = 0.7885 * Math.cos(theta), ci = 0.7885 * Math.sin(theta);
        cr += 0.05 * P.dx * P.strength; ci += 0.05 * P.dy * P.strength;
        const MAX = 64, LOG2 = Math.log(2);
        for (let j = 0; j < G.ny; j++) {
            const y0 = (j * G.g - H / 2) * scale;
            for (let i = 0; i < G.nx; i++) {
                let x = (i * G.g - W / 2) * scale, y = y0, n = 0, x2 = x * x, y2 = y * y;
                while (n < MAX && x2 + y2 < 256) { y = 2 * x * y + ci; x = x2 - y2 + cr; x2 = x * x; y2 = y * y; n++; }
                const c = j * G.nx + i;
                G.F[c] = n >= MAX ? MAX : n + 1 - Math.log(Math.log(x2 + y2) / 2) / LOG2;
            }
        }
        const band = (k) => k < 6 ? 1 : (k < 14 ? 2 : 0); // water outside, plant, fire at the boundary
        contours(G.F, G.nx, G.ny, G.g, juliaLevels, (k) => band(k) * 2 + (k % 4 === 0 ? 1 : 0), G.groups);
        for (let n = 0; n < 3; n++) {
            strokeSegments(ctx, G.groups[n * 2], colors[n], n === 0 ? 0.45 : 0.3, 0.8);
            strokeSegments(ctx, G.groups[n * 2 + 1], colors[n], 0.6, 1.2);
        }
    }

    // e) A hyperbolic fractal. Four circles in a ring, each tangent to the
    //    next, and every circle their inversions make of them: they pile up
    //    on the limit set of the group the four inversions generate (a
    //    Kleinian group, as in Indra's Pearls). When the circles cut the unit
    //    circle at right angles the group keeps the disk, the limit set is
    //    that circle and the picture is a tessellation of the hyperbolic
    //    plane, as in (a). Bend them and the limit set becomes a fractal
    //    curve, as the Julia sets of (d): the number of inversions a point
    //    needs to leave the circles plays the role of the escape time.
    //    The bend breathes slowly; the pointer's side of the page sets it.
    function necklace(bend) {
        // centres on the axes, tangency points on the diagonals of the unit circle
        const d1 = Math.SQRT2 * (1 + bend);
        const px = Math.SQRT1_2, py = Math.SQRT1_2;   // where circles 0 and 1 touch
        const ex = d1 - px, ey = -py;                 // from that point to centre 0
        const d2 = (ex * py - ey * px) / ex;          // centre 1 on the y axis, on the same line
        const circles = [];
        for (let k = 0; k < 4; k++) {
            const d = k % 2 ? d2 : d1, a = k * Math.PI / 2;
            const cx = d * Math.cos(a), cy = d * Math.sin(a);
            circles.push([cx, cy, Math.hypot(cx - Math.cos(a + Math.PI / 4), cy - Math.sin(a + Math.PI / 4))]);
        }
        return circles;
    }

    // image of circle S = [x, y, r] under inversion in circle K
    function invertCircle(S, K) {
        const dx = S[0] - K[0], dy = S[1] - K[1];
        const f = K[2] * K[2] / (dx * dx + dy * dy - S[2] * S[2]);
        return [K[0] + f * dx, K[1] + f * dy, Math.abs(f) * S[2]];
    }

    // groups: the four circles, then colour (fire, water, plant by depth) x size
    const necklaceGroups = Array.from({ length: 10 }, () => []);
    const SIZE_ALPHA = [0.45, 0.32, 0.16];
    // ?bend=0 holds the tessellation still, ?bend=0.3 a fractal (range -0.35..0.35)
    const fixedBend = (() => {
        const b = parseFloat(new URLSearchParams(location.search).get('bend'));
        return Number.isFinite(b) ? Math.max(-0.35, Math.min(0.35, b)) : null;
    })();
    function drawNecklace(ctx, W, H, t, P, colors) {
        const F = diskFrame(W, H);
        let bend = 0.3 * Math.sin(0.06 * t);
        bend += (0.3 * Math.max(-1, Math.min(1, P.dx)) - bend) * P.strength;
        if (fixedBend !== null) bend = fixedBend;
        const base = necklace(bend);
        const minR = 0.7 / F.R;
        for (const g of necklaceGroups) g.length = 0;
        for (const K of base) necklaceGroups[0].push(K[0], K[1], K[2]);
        const big = 40 / F.R, small = 6 / F.R;
        // breadth first, so a budget cut leaves every region equally deep;
        // the circles inside K are the inversions in K of its siblings
        const queue = [];
        for (let m = 0; m < 4; m++) queue.push([base[m], base.filter((_, n) => n !== m), 1]);
        let budget = 16000;
        for (let head = 0; head < queue.length && budget > 0; head++) {
            const [K, sibs, depth] = queue[head];
            const kids = sibs.map(S => invertCircle(S, K));
            for (let i = 0; i < kids.length; i++) {
                const ch = kids[i];
                if (ch[2] < minR) continue;
                const size = ch[2] > big ? 0 : (ch[2] > small ? 1 : 2);
                necklaceGroups[1 + (depth % 3) * 3 + size].push(ch[0], ch[1], ch[2]);
                budget--;
                queue.push([ch, [K, ...kids.filter((_, j) => j !== i)], depth + 1]);
            }
        }
        const rot = 0.01 * t, c = Math.cos(rot), s = Math.sin(rot);
        for (let g = 0; g < necklaceGroups.length; g++) {
            const L = necklaceGroups[g];
            ctx.beginPath();
            for (let n = 0; n < L.length; n += 3) {
                const x = F.ox + F.R * (L[n] * c - L[n + 1] * s);
                const y = F.oy + F.R * (L[n] * s + L[n + 1] * c);
                const r = F.R * L[n + 2];
                ctx.moveTo(x + r, y);
                ctx.arc(x, y, r, 0, TAU);
            }
            ctx.strokeStyle = g === 0 ? colors[0] : colors[Math.floor((g - 1) / 3)];
            ctx.globalAlpha = g === 0 ? 0.5 : SIZE_ALPHA[(g - 1) % 3];
            ctx.lineWidth = g === 0 ? 1.2 : 0.8;
            ctx.stroke();
        }
    }

    // f) Spirals. The same idea with Möbius maps instead of inversions: the
    //    two-generator groups of Grandma's recipe (Indra's Pearls, box 21),
    //    whose commutator is parabolic, so the limit set is one closed curve.
    //    Traces ta = tb = 3 give a Fuchsian group and the curve is the unit
    //    circle; moving them to 1.92 + 0.08i keeps the group discrete
    //    (quasi-Fuchsian) and the curve grows the spirals of a Julia set.
    //    The curve is drawn with the depth-first search of box 23. The
    //    deformation goes back and forth; the pointer's side of the page
    //    sets it (left the circle, right the spirals).
    const cx_ = (re, im) => [re, im || 0];
    const cadd = (a, b) => [a[0] + b[0], a[1] + b[1]];
    const csub = (a, b) => [a[0] - b[0], a[1] - b[1]];
    const cmul = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
    const cdiv = (a, b) => {
        const d = b[0] * b[0] + b[1] * b[1];
        return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d];
    };
    const cabs = (a) => Math.hypot(a[0], a[1]);
    const csqrt = (a) => {
        const r = cabs(a);
        return [Math.sqrt((r + a[0]) / 2), (a[1] < 0 ? -1 : 1) * Math.sqrt(Math.max(0, (r - a[0]) / 2))];
    };
    // 2x2 complex matrices as [a, b, c, d]
    const mmul = (m, n) => [
        cadd(cmul(m[0], n[0]), cmul(m[1], n[2])), cadd(cmul(m[0], n[1]), cmul(m[1], n[3])),
        cadd(cmul(m[2], n[0]), cmul(m[3], n[2])), cadd(cmul(m[2], n[1]), cmul(m[3], n[3]))];
    const minv = (m) => {
        const det = csub(cmul(m[0], m[3]), cmul(m[1], m[2]));
        return [cdiv(m[3], det), cdiv([-m[1][0], -m[1][1]], det), cdiv([-m[2][0], -m[2][1]], det), cdiv(m[0], det)];
    };
    const mob = (m, z) => z === null ? null : cdiv(cadd(cmul(m[0], z), m[1]), cadd(cmul(m[2], z), m[3]));
    function fixpt(m) { // the attracting fixed point (the only one when parabolic)
        if (cabs(m[2]) < 1e-12) return null;
        const amd = csub(m[0], m[3]);
        const sq = csqrt(cadd(cmul(amd, amd), cmul(cx_(4), cmul(m[1], m[2]))));
        const z1 = cdiv(cadd(amd, sq), cmul(cx_(2), m[2])), z2 = cdiv(csub(amd, sq), cmul(cx_(2), m[2]));
        return cabs(cadd(cmul(m[2], z1), m[3])) >= cabs(cadd(cmul(m[2], z2), m[3])) ? z1 : z2;
    }

    // ta = tb = t(s), followed from the Fuchsian end so tab stays on one branch
    const SPIRAL_END = [1.92, 0.08];
    function traces(s) {
        let tab = null, t = null;
        const steps = Math.max(1, Math.ceil(s * 40));
        for (let k = 0; k <= steps; k++) {
            const u = s * k / steps;
            t = [3 + u * (SPIRAL_END[0] - 3), u * SPIRAL_END[1]];
            const t2 = cmul(t, t);
            const d = csqrt(csub(cmul(t2, t2), cmul(cx_(8), t2)));
            const r1 = cmul(cx_(0.5), cadd(t2, d)), r2 = cmul(cx_(0.5), csub(t2, d));
            tab = tab === null ? r2 : (cabs(csub(r1, tab)) < cabs(csub(r2, tab)) ? r1 : r2);
        }
        return { ta: t, tb: t, tab };
    }

    function grandmaGroup(ta, tb, tab) {
        const I = cx_(0, 1);
        const z0 = cdiv(cmul(csub(tab, cx_(2)), tb), cadd(csub(cmul(tb, tab), cmul(cx_(2), ta)), cmul(cmul(cx_(2), I), tab)));
        const ta2 = cmul(cx_(0.5), ta);
        const num = csub(cmul(ta, tab), cmul(cx_(2), tb));
        const a = [ta2,
            cdiv(cadd(num, cx_(0, 4)), cmul(cadd(cmul(cx_(2), tab), cx_(4)), z0)),
            cdiv(cmul(csub(num, cx_(0, 4)), z0), csub(cmul(cx_(2), tab), cx_(4))),
            ta2];
        const b = [cmul(cx_(0.5), csub(tb, cx_(0, 2))), cmul(cx_(0.5), tb), cmul(cx_(0.5), tb), cmul(cx_(0.5), cadd(tb, cx_(0, 2)))];
        return [a, b, minv(a), minv(b)];
    }

    // circle through three points [x, y], or null when they are in a line
    function circle3(a, b, c) {
        const d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]));
        if (Math.abs(d) < 1e-12) return null;
        const a2 = a[0] * a[0] + a[1] * a[1], b2 = b[0] * b[0] + b[1] * b[1], c2 = c[0] * c[0] + c[1] * c[1];
        const x = (a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d;
        const y = (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d;
        return [x, y, Math.hypot(a[0] - x, a[1] - y)];
    }

    // The two lines joining the cusps p and q at the ends of a piece of curve
    // through r, one on each side: the arcs of the circle through p and q
    // that meets the circle through p, r, q at right angles. When the curve
    // is the unit circle they are the geodesics of the disk and of its
    // outside. Returns a middle point of each, [inside, outside]; the curve
    // runs counterclockwise around the inside.
    function cuspLineMids(p, r, q) {
        if (!p || !r || !q) return null;
        const K = circle3(p, r, q);
        if (!K) return null;
        const mx = (p[0] + q[0]) / 2 - K[0], my = (p[1] + q[1]) / 2 - K[1];
        const m2 = mx * mx + my * my;
        if (m2 < 1e-12) return null;
        const ox = K[0] + K[2] * K[2] * mx / m2, oy = K[1] + K[2] * K[2] * my / m2;   // pole of the chord
        const rO = Math.hypot(ox - p[0], oy - p[1]), dl = Math.hypot(K[0] - ox, K[1] - oy);
        const near = [ox + rO * (K[0] - ox) / dl, oy + rO * (K[1] - oy) / dl];
        const far = [ox - rO * (K[0] - ox) / dl, oy - rO * (K[1] - oy) / dl];
        const leftTurn = (r[0] - p[0]) * (q[1] - r[1]) - (r[1] - p[1]) * (q[0] - r[0]) > 0;
        return leftTurn ? [near, far] : [far, near];
    }

    // Segments of the limit set, flat [x0,y0,x1,y1,x2,y2, ...] per generator
    // tag, in screen coordinates. With lines, also each piece's cusp lines.
    function limitSet(gens, eps, budget, toScreen, out, lines) {
        const fix = [], mids = [];
        // a word ending in letter i is followed, at the two ends of its piece
        // of curve, by the commutators that end in i, and in its middle by i
        for (let i = 0; i < 4; i++) {
            const right = mmul(mmul(mmul(gens[(i + 1) % 4], gens[(i + 2) % 4]), gens[(i + 3) % 4]), gens[i]);
            const left = mmul(mmul(mmul(gens[(i + 3) % 4], gens[(i + 2) % 4]), gens[(i + 1) % 4]), gens[i]);
            fix.push([fixpt(right), fixpt(gens[i]), fixpt(left)]);
            mids.push(lines ? cuspLineMids(fix[i][0], fix[i][1], fix[i][2]) : null);
        }
        const ok = z => z !== null && Number.isFinite(z[0]) && Number.isFinite(z[1]);
        const stack = [];
        for (let i = 0; i < 4; i++) stack.push([gens[i], i, 1]);
        while (stack.length && budget > 0) {
            const [W, tag, lev] = stack.pop();
            const P = fix[tag].map(z => mob(W, z));
            if (!P.every(ok)) continue;
            const S = P.map(toScreen);
            if (lines && mids[tag] && lev <= (lines.maxLev || Infinity) &&
                Math.hypot(S[0][0] - S[2][0], S[0][1] - S[2][1]) > lines.minChord) {
                const Min = mob(W, mids[tag][0]), Mout = mob(W, mids[tag][1]);
                if (ok(Min) && ok(Mout)) addCuspLines(lines.out, S[0], toScreen(Min), toScreen(Mout), S[2]);
            }
            if (lev >= 60 || Math.max(cabs(csub(P[0], P[1])), cabs(csub(P[1], P[2]))) < eps) {
                out[tag].push(S[0][0], S[0][1], S[1][0], S[1][1], S[2][0], S[2][1]);
                budget--;
                continue;
            }
            for (const j of [(tag + 1) % 4, tag, (tag + 3) % 4]) stack.push([mmul(W, gens[j]), j, lev + 1]);
        }
    }

    // The two lines between cusps a and b: the arcs of one circle (through
    // a, b and both middles), the inside one through mIn, the outside one
    // through mOut. Six numbers each: [r, cx, cy, from, to, anticlockwise],
    // or for a straight line [-1, x0, y0, x1, y1, 0], kept as visible pieces.
    // out: six lists, side (inside, outside) x size (small, middle, big).
    function addCuspLines(out, a, mIn, mOut, b) {
        const area = (p, q, r) => Math.abs((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]));
        // the best conditioned three of the four points fix the circle
        const triples = [[a, mIn, b], [a, mOut, b], [a, mIn, mOut], [b, mIn, mOut]];
        let best = triples[0], bestArea = -1;
        for (const T of triples) { const A = area(T[0], T[1], T[2]); if (A > bestArea) { bestArea = A; best = T; } }
        const C = circle3(best[0], best[1], best[2]);
        if (!C || C[2] > 2e4) {
            // a straight line: the segment a-b on one side, the two rays on the other
            const dx = b[0] - a[0], dy = b[1] - a[1], L2 = dx * dx + dy * dy || 1;
            const along = m => ((m[0] - a[0]) * dx + (m[1] - a[1]) * dy) / L2;
            const segSide = Math.abs(along(mIn) - 0.5) < Math.abs(along(mOut) - 0.5) ? 0 : 1;
            const k = 4000 / Math.sqrt(L2);
            out[segSide * 3 + 2].push(-1, a[0], a[1], b[0], b[1], 0);
            out[(1 - segSide) * 3 + 2].push(-1, a[0], a[1], a[0] - k * dx, a[1] - k * dy, 0);
            out[(1 - segSide) * 3 + 2].push(-1, b[0], b[1], b[0] + k * dx, b[1] + k * dy, 0);
            return;
        }
        const norm = x => ((x % TAU) + TAU) % TAU;
        const ang = p => Math.atan2(p[1] - C[1], p[0] - C[0]);
        const fa = ang(a), fb = ang(b), up = norm(fb - fa);
        // which way round from a to b passes through each middle; trust the
        // middle further from both ends, the other one lies the other way
        const gap = m => { const f = norm(ang(m) - fa); return Math.min(f, Math.abs(up - f), TAU - f); };
        const ref = gap(mIn) >= gap(mOut) ? 0 : 1;
        const refUp = norm(ang(ref === 0 ? mIn : mOut) - fa) < up;
        const inUp = ref === 0 ? refUp : !refUp;
        // by size: small lines hug the curve, big ones sweep the page
        const size = C[2] < 60 ? 0 : (C[2] < 250 ? 1 : 2);
        out[size].push(C[2], C[0], C[1], fa, fb, inUp ? 0 : 1);
        out[3 + size].push(C[2], C[0], C[1], fa, fb, inUp ? 1 : 0);
    }
    function strokeArcs(ctx, list) {
        ctx.beginPath();
        for (let n = 0; n < list.length; n += 6) {
            if (list[n] < 0) {
                ctx.moveTo(list[n + 1], list[n + 2]); ctx.lineTo(list[n + 3], list[n + 4]);
            } else {
                const r = list[n], cx = list[n + 1], cy = list[n + 2], a1 = list[n + 3];
                ctx.moveTo(cx + r * Math.cos(a1), cy + r * Math.sin(a1));
                ctx.arc(cx, cy, r, a1, list[n + 4], list[n + 5] === 1);
            }
        }
        ctx.stroke();
    }

    // Exact squared distance transform along one line (Felzenszwalb and Huttenlocher)
    function edt1d(f, n, d, v, z) {
        let k = 0; v[0] = 0; z[0] = -Infinity; z[1] = Infinity;
        for (let q = 1; q < n; q++) {
            let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
            while (s <= z[k]) { k--; s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]); }
            k++; v[k] = q; z[k] = s; z[k + 1] = Infinity;
        }
        k = 0;
        for (let q = 0; q < n; q++) {
            while (z[k + 1] < q) k++;
            d[q] = (q - v[k]) * (q - v[k]) + f[v[k]];
        }
    }

    // Level lines of log(distance to the curve), on each side of it: lines at
    // a fixed hyperbolic distance from the curve, since the hyperbolic metric
    // of each side is about 1 / distance (Koebe). Groups: side x near, middle, far.
    function levelLines(curve, W, H, groups, dists) {
        let x0 = 0, y0 = 0, x1 = W, y1 = H;
        for (const L of curve) for (let n = 0; n < L.length; n += 2) {
            x0 = Math.min(x0, L[n]); x1 = Math.max(x1, L[n]); y0 = Math.min(y0, L[n + 1]); y1 = Math.max(y1, L[n + 1]);
        }
        x0 -= 40; y0 -= 40; x1 += 40; y1 += 40;
        const g = Math.max(4, Math.ceil(Math.sqrt((x1 - x0) * (y1 - y0) / 90000)));
        const nx = Math.ceil((x1 - x0) / g) + 1, ny = Math.ceil((y1 - y0) / g) + 1, N = nx * ny;
        const BIG = 1e20, D = new Float64Array(N).fill(BIG), seed = new Uint8Array(N);
        const mark = (x, y) => {
            const i = Math.round((x - x0) / g), j = Math.round((y - y0) / g);
            if (i >= 0 && j >= 0 && i < nx && j < ny) { D[j * nx + i] = 0; seed[j * nx + i] = 1; }
        };
        for (const L of curve) for (let n = 0; n < L.length; n += 6) {
            for (let e = 0; e < 4; e += 2) {
                const ax = L[n + e], ay = L[n + e + 1], bx = L[n + e + 2], by = L[n + e + 3];
                const steps = Math.ceil(Math.hypot(bx - ax, by - ay) / (g / 2)) || 1;
                for (let k = 0; k <= steps; k++) mark(ax + (bx - ax) * k / steps, ay + (by - ay) * k / steps);
            }
        }
        const m = Math.max(nx, ny), f = new Float64Array(m), d = new Float64Array(m);
        const v = new Int32Array(m), z = new Float64Array(m + 1);
        for (let i = 0; i < nx; i++) {
            for (let j = 0; j < ny; j++) f[j] = D[j * nx + i];
            edt1d(f, ny, d, v, z);
            for (let j = 0; j < ny; j++) D[j * nx + i] = d[j];
        }
        for (let j = 0; j < ny; j++) {
            for (let i = 0; i < nx; i++) f[i] = D[j * nx + i];
            edt1d(f, nx, d, v, z);
            for (let i = 0; i < nx; i++) D[j * nx + i] = d[i];
        }
        // the outside: what the border reaches without crossing the curve
        const outside = new Uint8Array(N), queue = new Int32Array(N);
        let qh = 0, qt = 0;
        const push = c => { if (!seed[c] && !outside[c]) { outside[c] = 1; queue[qt++] = c; } };
        for (let i = 0; i < nx; i++) { push(i); push((ny - 1) * nx + i); }
        for (let j = 0; j < ny; j++) { push(j * nx); push(j * nx + nx - 1); }
        while (qh < qt) {
            const c = queue[qh++], i = c % nx;
            if (i > 0) push(c - 1); if (i < nx - 1) push(c + 1);
            if (c >= nx) push(c - nx); if (c < N - nx) push(c + nx);
        }
        const Fv = new Float32Array(N);
        for (let c = 0; c < N; c++) Fv[c] = Math.log(Math.max(Math.sqrt(D[c]) * g, 0.5));
        const levels = [];
        if (dists) for (const d of dists) levels.push(Math.log(d));
        else for (let k = 0; 4 * Math.pow(1.3, k) < 700; k++) levels.push(Math.log(4 * Math.pow(1.3, k)));
        for (const G of groups) G.length = 0;
        contours(Fv, nx, ny, g, levels, (k, c) => {
            const side = outside[seed[c] ? c + nx + 1 : c] ? 1 : 0;
            return side * 3 + Math.min(2, Math.floor(3 * k / levels.length));
        }, groups);
        for (const G of groups) for (let n = 0; n < G.length; n += 2) { G[n] += x0; G[n + 1] += y0; }
    }

    // Shared by f, g and h: the deformation, and the curve and its lines,
    // searched again only when the shape has moved.
    const spiral = { W: 0, H: 0, s: -1, extra: '', version: 0, curve: [[], [], [], []], lines: [[], [], [], [], [], []], levels: [[], [], [], [], [], []] };
    // ?shape=0 holds the circle still, ?shape=1 the spirals
    const fixedShape = (() => {
        const v = parseFloat(new URLSearchParams(location.search).get('shape'));
        return Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : null;
    })();
    function updateSpiral(W, H, t, P, extra) {
        const u = 0.5 - 0.5 * Math.cos(0.07 * t);
        let s = 1 - (1 - u) * (1 - u);               // lingers on the spirals
        s += (Math.max(0, Math.min(1, (P.dx + 1) / 2)) - s) * P.strength;
        if (fixedShape !== null) s = fixedShape;
        if (spiral.W === W && spiral.H === H && spiral.extra === extra && Math.abs(s - spiral.s) <= 0.0015) return spiral;
        const F = diskFrame(W, H);
        const unit = F.R * (1 - 0.22 * s ** 4);       // shrink only as the spirals open
        // turned a quarter, so the spirals open towards the side margins
        const toScreen = z => [F.ox - unit * z[1], F.oy + unit * z[0]];
        const { ta, tb, tab } = traces(s);
        for (const L of spiral.curve) L.length = 0;
        for (const L of spiral.lines) L.length = 0;
        const lines = extra === 'lines' ? { minChord: 3, out: spiral.lines }
            : (extra === 'sparse' ? { minChord: 25, maxLev: 3, out: spiral.lines } : null);
        limitSet(grandmaGroup(ta, tb, tab), 3 / unit, 30000, toScreen, spiral.curve, lines);
        if (extra === 'levels') levelLines(spiral.curve, W, H, spiral.levels);
        if (extra === 'sparse') levelLines(spiral.curve, W, H, spiral.levels, [20, 40, 80, 160, 320]);
        Object.assign(spiral, { W, H, s, extra, version: spiral.version + 1 });
        return spiral;
    }
    function strokeCurve(ctx, curve, color, alpha) {
        ctx.beginPath();
        for (const L of curve) for (let n = 0; n < L.length; n += 6) {
            ctx.moveTo(L[n], L[n + 1]); ctx.lineTo(L[n + 2], L[n + 3]); ctx.lineTo(L[n + 4], L[n + 5]);
        }
        ctx.strokeStyle = color; ctx.globalAlpha = alpha; ctx.lineWidth = 1;
        ctx.stroke();
    }

    function drawSpirals(ctx, W, H, t, P, colors) {
        const S = updateSpiral(W, H, t, P, '');
        const tagColor = [colors[0], colors[1], colors[2], colors[1]];
        for (let g = 0; g < 4; g++) strokeCurve(ctx, [S.curve[g]], tagColor[g], 0.6);
    }

    // g) f with its level lines: fire inside the curve, water outside
    function drawSpiralLevels(ctx, W, H, t, P, colors) {
        const S = updateSpiral(W, H, t, P, 'levels');
        const alpha = [0.5, 0.32, 0.18];
        for (let side = 0; side < 2; side++) for (let b = 0; b < 3; b++) {
            strokeSegments(ctx, S.levels[side * 3 + b], colors[side === 0 ? 0 : 1], alpha[b], 0.8);
        }
        strokeCurve(ctx, S.curve, colors[2], 0.7);
    }

    // h) f with its hyperbolic lines: fire inside the curve, water outside
    function drawSpiralLines(ctx, W, H, t, P, colors) {
        const S = updateSpiral(W, H, t, P, 'lines');
        ctx.lineWidth = 0.8;
        const alpha = [0.42, 0.22, 0.08];
        for (let side = 0; side < 2; side++) for (let size = 0; size < 3; size++) {
            ctx.strokeStyle = colors[side === 0 ? 0 : 1];
            ctx.globalAlpha = alpha[size];
            strokeArcs(ctx, S.lines[side * 3 + size]);
        }
        strokeCurve(ctx, S.curve, colors[2], 0.7);
    }

    // i) Simple, as Fel's: few lines, one slow motion. A few geodesics of the
    //    Farey tessellation (depth 3 at most) on the boundary of the disk,
    //    carried by a slow disk automorphism, and a few outer level lines of
    //    a Julia set, the smooth lobed ones before they pile up on the fractal.
    //    The pointer leans the disk and nudges c.
    // The Farey tessellation in its symmetric position: an ideal triangle with
    // its corners at the cube roots of unity, then each edge's mirror
    // triangle, three times. Each edge as [angle, angle, depth].
    const fareyFew = (() => {
        const edges = [];
        const pt = a => [Math.cos(a), Math.sin(a)];
        const reflect = (a, b, o) => {
            // the corner opposite edge ab, mirrored in the geodesic through a and b
            const P = pt(a), Q = pt(b), O = pt(o);
            const cross = P[0] * Q[1] - P[1] * Q[0];
            const cx = (Q[1] - P[1]) / cross, cy = (P[0] - Q[0]) / cross;   // centre of the geodesic circle
            const r2 = cx * cx + cy * cy - 1, dx = O[0] - cx, dy = O[1] - cy, d2 = dx * dx + dy * dy;
            return Math.atan2(cy + r2 * dy / d2, cx + r2 * dx / d2);
        };
        const rec = (a, b, o, depth) => {
            edges.push([a, b, depth]);
            if (depth === 3) return;
            const g = reflect(a, b, o);
            rec(a, g, b, depth + 1);
            rec(g, b, a, depth + 1);
        };
        const v = [Math.PI / 2, Math.PI / 2 + TAU / 3, Math.PI / 2 + 2 * TAU / 3];
        rec(v[0], v[1], v[2], 0); rec(v[1], v[2], v[0], 0); rec(v[2], v[0], v[1], 0);
        return edges;
    })();
    const fewLevels = [3, 4, 5, 6, 7, 8, 9];
    function drawFareyJulia(ctx, W, H, t, P, colors) {
        // Julia level lines
        const G = ensureGrid(W, H, 4, 2);
        const scale = 3.5 / Math.max(W, 1.6 * H);
        const theta = 2.25 + 0.01 * t;
        let cr = 0.7885 * Math.cos(theta), ci = 0.7885 * Math.sin(theta);
        cr += 0.04 * P.dx * P.strength; ci += 0.04 * P.dy * P.strength;
        const MAX = 40, LOG2 = Math.log(2);
        for (let j = 0; j < G.ny; j++) {
            const y0 = (j * G.g - H / 2) * scale;
            for (let i = 0; i < G.nx; i++) {
                let x = (i * G.g - W / 2) * scale, y = y0, n = 0, x2 = x * x, y2 = y * y;
                while (n < MAX && x2 + y2 < 256) { y = 2 * x * y + ci; x = x2 - y2 + cr; x2 = x * x; y2 = y * y; n++; }
                G.F[j * G.nx + i] = n >= MAX ? MAX : n + 1 - Math.log(Math.log(x2 + y2) / 2) / LOG2;
            }
        }
        contours(G.F, G.nx, G.ny, G.g, fewLevels, (k) => (k % 3 === 1 ? 1 : 0), G.groups);
        strokeSegments(ctx, G.groups[0], colors[0], 0.38, 0.9);
        strokeSegments(ctx, G.groups[1], colors[0], 0.6, 1.3);
        // Farey geodesics
        const F = diskFrame(W, H);
        let ax = 0.28 * Math.cos(0.04 * t), ay = 0.22 * Math.sin(0.03 * t);
        ax += (0.45 * P.dx - ax) * P.strength; ay += (0.45 * P.dy - ay) * P.strength;
        const phi = 0.012 * t, c = Math.cos(phi), s = Math.sin(phi);
        const u = [0, 0], v = [0, 0];
        for (const strong of [false, true]) {
            ctx.beginPath();
            for (const e of fareyFew) {
                if ((e[2] <= 1) !== strong) continue;
                mobius(Math.cos(e[0]), Math.sin(e[0]), ax, ay, c, s, u);
                mobius(Math.cos(e[1]), Math.sin(e[1]), ax, ay, c, s, v);
                if (Math.hypot(u[0] - v[0], u[1] - v[1]) * F.R < 1.5) continue;
                geodesic(ctx, F, u[0], u[1], v[0], v[1]);
            }
            ctx.strokeStyle = colors[1];
            ctx.globalAlpha = strong ? 0.55 : 0.38;
            ctx.lineWidth = strong ? 1.2 : 0.9;
            ctx.stroke();
        }
    }

    // j) The Farey tessellation outside a Julia set. For c in the main
    //    cardioid the filled Julia set K_c is connected and its Böttcher map
    //    is the Riemann map of the outside: it carries the outside of the unit
    //    disk, with its hyperbolic metric, onto the outside of K_c. Carried
    //    through it, the circles |w| = r around infinity become the level
    //    lines of the Green's function (the Julia set's equipotentials), and
    //    the Farey geodesics become geodesics of the outside of K_c, ending
    //    where rational external rays land. With c = 0 it is Farey exactly;
    //    as c moves out in the cardioid the boundary turns fractal.
    function bottcherC(t, P) {
        const u = 0.5 - 0.5 * Math.cos(0.06 * t);
        let lam = 0.95 * (1 - (1 - u) * (1 - u));
        lam += (0.95 * Math.max(0, Math.min(1, (P.dx + 1) / 2)) - lam) * P.strength;
        if (fixedShape !== null) lam = 0.95 * fixedShape;
        const th = 2.1 + 0.015 * t;   // slowly round the cardioid
        return [lam * (Math.cos(th) / 2 - Math.cos(2 * th) / 4), lam * (Math.sin(th) / 2 - Math.sin(2 * th) / 4)];
    }

    // The point outside K_c whose Böttcher coordinate is w (|w| > 1): Newton's
    // method on f^n(z) = w^(2^n), with |w^(2^n)| large, from a nearby guess z.
    function psi(wx, wy, cr, ci, zx, zy) {
        const lw = 0.5 * Math.log(wx * wx + wy * wy);
        let n = 0;
        while (n < 40 && lw * Math.pow(2, n) < 7) n++;
        const p2 = Math.pow(2, n), mag = Math.exp(lw * p2), ang = Math.atan2(wy, wx) * p2;
        const Wx = mag * Math.cos(ang), Wy = mag * Math.sin(ang);
        for (let it = 0; it < 30; it++) {
            let x = zx, y = zy, dx = 1, dy = 0;
            for (let k = 0; k < n; k++) {
                const ndx = 2 * (x * dx - y * dy), ndy = 2 * (x * dy + y * dx);
                dx = ndx; dy = ndy;
                const nx = x * x - y * y + cr; y = 2 * x * y + ci; x = nx;
            }
            const ex = x - Wx, ey = y - Wy, d2 = dx * dx + dy * dy;
            const sx = (ex * dx + ey * dy) / d2, sy = (ey * dx - ex * dy) / d2;
            zx -= sx; zy -= sy;
            if (sx * sx + sy * sy < 1e-24 * (1 + zx * zx + zy * zy)) break;
        }
        return [zx, zy];
    }

    // A Farey edge outside the unit disk (the outer arc of the circle through
    // e^{ia}, e^{ib} at right angles to it), carried by psi: two polylines
    // from the arc's far point to each end, reached by coming in from infinity
    // along a ray, in small steps so Newton stays on the right point.
    function fareyOutside(a, b, cr, ci, toScreen) {
        let d = b - a;
        while (d > Math.PI) d -= TAU; while (d <= -Math.PI) d += TAU;
        const g = Math.abs(d) / 2, mu = a + d / 2;
        const oc = 1 / Math.cos(g), rho = Math.tan(g), ox = oc * Math.cos(mu), oy = oc * Math.sin(mu);
        const apex = oc + rho;
        let z = [100 * Math.cos(mu), 100 * Math.sin(mu)];
        for (let r = 100; r > apex; r = 1 + (r - 1) * 0.8) z = psi(r * Math.cos(mu), r * Math.sin(mu), cr, ci, z[0], z[1]);
        const z0 = psi(apex * Math.cos(mu), apex * Math.sin(mu), cr, ci, z[0], z[1]);
        const halves = [];
        for (const end of [a, b]) {
            const fe = Math.atan2(Math.sin(end) - oy, Math.cos(end) - ox);
            let span = fe - mu;
            while (span > Math.PI) span -= TAU; while (span <= -Math.PI) span += TAU;
            const sgn = Math.sign(span);
            const line = [toScreen(z0)];
            let f = mu, zz = z0;
            for (let step = 0; step < 400; step++) {
                const wx = ox + rho * Math.cos(f), wy = oy + rho * Math.sin(f);
                const gap = Math.hypot(wx, wy) - 1;
                if (gap < 0.003) break;
                f += sgn * Math.min(0.05, 0.12 * gap / rho);
                if (sgn * (f - (mu + span)) > 0) break;
                zz = psi(ox + rho * Math.cos(f), oy + rho * Math.sin(f), cr, ci, zz[0], zz[1]);
                line.push(toScreen(zz));
            }
            halves.push(line);
        }
        return halves;
    }

    // ln r for the circles |w| = r at hyperbolic distance 0.6 k from infinity
    const bottcherLevels = [1, 2, 3, 4, 5, 6, 7, 8].map(k => Math.log(1 / Math.tanh(0.3 * k))).reverse();
    const bottcher = { key: '', version: 0, geo: [[], []], lev: [[], []], julia: [] };
    function updateBottcher(W, H, t, P) {
        const [cr, ci] = bottcherC(t, P);
        const key = [W, H, Math.round(cr / 0.003), Math.round(ci / 0.003)].join('|');
        if (key === bottcher.key) return bottcher;
        const F = diskFrame(W, H), unit = F.R;
        const toScreen = z => [F.ox + unit * z[0], F.oy + unit * z[1]];
        // geodesics: two groups, the first two depths strong
        for (const L of bottcher.geo) L.length = 0;
        for (const e of fareyFew) {
            for (const line of fareyOutside(e[0], e[1], cr, ci, toScreen)) {
                const out = bottcher.geo[e[2] <= 1 ? 1 : 0];
                for (let n = 1; n < line.length; n++) out.push(line[n - 1][0], line[n - 1][1], line[n][0], line[n][1]);
            }
        }
        // equipotentials: level lines of the Green's function on a grid
        const G = ensureGrid(W, H, 4, 2);
        for (let j = 0; j < G.ny; j++) {
            const y0 = (j * G.g - F.oy) / unit;
            for (let i = 0; i < G.nx; i++) {
                let x = (i * G.g - F.ox) / unit, y = y0, n = 0, x2 = x * x, y2 = y * y;
                while (n < 80 && x2 + y2 < 1e8) { y = 2 * x * y + ci; x = x2 - y2 + cr; x2 = x * x; y2 = y * y; n++; }
                G.F[j * G.nx + i] = x2 + y2 < 1e8 ? 0 : 0.5 * Math.log(x2 + y2) / Math.pow(2, n);
            }
        }
        contours(G.F, G.nx, G.ny, G.g, bottcherLevels, (k) => (k % 3 === 2 ? 1 : 0), G.groups);
        bottcher.lev[0] = G.groups[0].slice(); bottcher.lev[1] = G.groups[1].slice();
        // the Julia set itself, as the level line just above it
        for (const L of G.groups) L.length = 0;
        contours(G.F, G.nx, G.ny, G.g, [Math.log(1.003)], () => 0, G.groups);
        bottcher.julia = G.groups[0].slice();
        bottcher.key = key; bottcher.version++;
        return bottcher;
    }
    function drawBottcher(ctx, W, H, t, P, colors) {
        const B = updateBottcher(W, H, t, P);
        strokeSegments(ctx, B.lev[0], colors[0], 0.4, 0.9);
        strokeSegments(ctx, B.lev[1], colors[0], 0.6, 1.3);
        strokeSegments(ctx, B.geo[0], colors[1], 0.38, 0.9);
        strokeSegments(ctx, B.geo[1], colors[1], 0.55, 1.2);
        strokeSegments(ctx, B.julia, colors[2], 0.6, 1);
    }

    // k) The modular group's escape time. Reducing a point of the hyperbolic
    //    plane by the modular group (the continued fraction algorithm) lifts
    //    it as high as it goes; that height is the analogue of a Julia set's
    //    escape time, and its level lines are horocycles, one at each rational
    //    cusp, tangent where two cusps are Farey neighbours (Ford circles). The
    //    Farey geodesics join the cusps. Drawn in the symmetric disk, levels
    //    0, 1 and 2 (each a hyperbolic distance 0.9 deeper), and the whole
    //    picture carried by the same slow motion as (a).
    const fordCircles = (() => {
        // horocycle at boundary angle a as [a, Euclidean radius]
        const inv = (S, K) => {
            const dx = S[0] - K[0], dy = S[1] - K[1], f = K[2] * K[2] / (dx * dx + dy * dy - S[2] * S[2]);
            return [K[0] + f * dx, K[1] + f * dy, Math.abs(f) * S[2]];
        };
        const geoCircle = (a, b) => {
            const cross = Math.cos(a) * Math.sin(b) - Math.sin(a) * Math.cos(b);
            const cx = (Math.sin(b) - Math.sin(a)) / cross, cy = (Math.cos(a) - Math.cos(b)) / cross;
            return [cx, cy, Math.sqrt(cx * cx + cy * cy - 1)];
        };
        const s0 = Math.sqrt(3) / (2 + Math.sqrt(3));   // three equal horocycles, each tangent to the others
        const v = [Math.PI / 2, Math.PI / 2 + TAU / 3, Math.PI / 2 + 2 * TAU / 3];
        const circ = a => [(1 - s0) * Math.cos(a), (1 - s0) * Math.sin(a), s0];
        const horo = new Map();
        const put = (a, C) => horo.set(Math.round(((a % TAU) + TAU) % TAU * 1e6), C);
        v.forEach(a => put(a, circ(a)));
        const rec = (a, b, o, Co, depth) => {
            if (depth === 3) return;
            const K = geoCircle(a, b);
            const O = [Math.cos(o), Math.sin(o)], dx = O[0] - K[0], dy = O[1] - K[1], d2 = dx * dx + dy * dy;
            const r2 = K[2] * K[2];
            const g = Math.atan2(K[1] + r2 * dy / d2, K[0] + r2 * dx / d2);
            const Cg = inv(Co, K);
            put(g, Cg);
            const Ca = horo.get(Math.round(((a % TAU) + TAU) % TAU * 1e6)), Cb = horo.get(Math.round(((b % TAU) + TAU) % TAU * 1e6));
            rec(a, g, b, Cb, depth + 1);
            rec(g, b, a, Ca, depth + 1);
        };
        rec(v[0], v[1], v[2], circ(v[2]), 0); rec(v[1], v[2], v[0], circ(v[0]), 0); rec(v[2], v[0], v[1], circ(v[1]), 0);
        // each horocycle and two deeper ones, the same hyperbolic distance apart
        const out = [];
        for (const C of horo.values()) {
            const r = Math.hypot(C[0], C[1]), bx = C[0] / r, by = C[1] / r;
            const d0 = 2 * Math.atanh(1 - 2 * C[2]);
            for (let k = 0; k < 3; k++) {
                const s = (1 - Math.tanh((d0 + 0.9 * k) / 2)) / 2;
                out.push([(1 - s) * bx, (1 - s) * by, s, k]);
            }
        }
        return out;
    })();
    function drawModular(ctx, W, H, t, P, colors) {
        const F = diskFrame(W, H);
        let ax = 0.28 * Math.cos(0.04 * t), ay = 0.22 * Math.sin(0.03 * t);
        ax += (0.45 * P.dx - ax) * P.strength; ay += (0.45 * P.dy - ay) * P.strength;
        const phi = 0.012 * t, c = Math.cos(phi), s = Math.sin(phi);
        const p = [0, 0], q = [0, 0], r = [0, 0];
        // horocycles: Möbius maps circles to circles, so map three points
        for (let k = 0; k < 3; k++) {
            ctx.beginPath();
            for (const C of fordCircles) {
                if (C[3] !== k) continue;
                mobius(C[0] + C[2], C[1], ax, ay, c, s, p);
                mobius(C[0] - C[2], C[1], ax, ay, c, s, q);
                mobius(C[0], C[1] + C[2], ax, ay, c, s, r);
                const K = circle3(p, q, r);
                if (!K || K[2] * F.R < 1.5) continue;
                const X = F.ox + F.R * K[0], Y = F.oy + F.R * K[1];
                ctx.moveTo(X + F.R * K[2], Y);
                ctx.arc(X, Y, F.R * K[2], 0, TAU);
            }
            ctx.strokeStyle = colors[0];
            ctx.globalAlpha = [0.55, 0.4, 0.28][k];
            ctx.lineWidth = k === 0 ? 1.2 : 0.9;
            ctx.stroke();
        }
        const u = [0, 0], v = [0, 0];
        for (const strong of [false, true]) {
            ctx.beginPath();
            for (const e of fareyFew) {
                if ((e[2] <= 1) !== strong) continue;
                mobius(Math.cos(e[0]), Math.sin(e[0]), ax, ay, c, s, u);
                mobius(Math.cos(e[1]), Math.sin(e[1]), ax, ay, c, s, v);
                if (Math.hypot(u[0] - v[0], u[1] - v[1]) * F.R < 1.5) continue;
                geodesic(ctx, F, u[0], u[1], v[0], v[1]);
            }
            ctx.strokeStyle = colors[1];
            ctx.globalAlpha = strong ? 0.55 : 0.38;
            ctx.lineWidth = strong ? 1.2 : 0.9;
            ctx.stroke();
        }
    }

    // l) The Kleinian curve of (f), sparse: six level lines at a fixed
    //    hyperbolic distance from it (fire) and the lines joining its cusps
    //    down to the third level (water), on both sides.
    function drawSparseKleinian(ctx, W, H, t, P, colors) {
        const S = updateSpiral(W, H, t, P, 'sparse');
        const alpha = [0.55, 0.4, 0.25];
        for (let side = 0; side < 2; side++) for (let b = 0; b < 3; b++) {
            strokeSegments(ctx, S.levels[side * 3 + b], colors[0], alpha[b], b === 0 ? 1.1 : 0.9);
        }
        ctx.lineWidth = 0.9;
        for (let side = 0; side < 2; side++) for (let size = 0; size < 3; size++) {
            ctx.strokeStyle = colors[1];
            ctx.globalAlpha = [0.6, 0.45, 0.25][size];
            strokeArcs(ctx, S.lines[side * 3 + size]);
        }
        strokeCurve(ctx, S.curve, colors[2], 0.45);
    }

    // m) (k) in the upper half-plane instead of the disk, one half-plane per
    //    side margin with its boundary line along the page's edge, so the
    //    picture fills the margins instead of a circle. At each rational p/q
    //    the horocycles are circles tangent to the edge (Ford circles,
    //    diameter 1/q^2, and two deeper levels); the Farey geodesics are
    //    half-circles between Farey neighbours, and the lines from each
    //    integer to infinity. Translating by 1 is in the modular group, so the
    //    slow drift along the edge has no seam.
    const halfPlane = (() => {
        const Q = 40, cusps = [[0, 1]], edges = [];
        (function rec(a, b, c, d) {
            edges.push([a / b, c / d, b * d]);
            const m = a + c, n = b + d;
            if (n > Q) return;
            cusps.push([m / n, n]);
            rec(a, b, m, n); rec(m, n, c, d);
        })(0, 1, 1, 1);
        return { cusps, edges };
    })();
    function drawHalfPlane(ctx, W, H, t, P, colors) {
        const margin = Math.max((W - 880) / 2, 0);
        const u = Math.max(margin, 160);                 // one unit along the edge, in pixels
        const drift = 0.015 * t + 0.25 * P.strength * (P.y / Math.max(H, 1) - 0.5);
        const sides = W < 600 ? [[0, 1, drift]] : [[0, 1, drift], [W, -1, 0.5 - drift]];
        const levels = [0, 1, 2].map(k => Math.exp(-0.9 * k));
        const horo = [[], [], []], geo = [[], [], []];   // by level, and by size
        for (const [x0, sg, sh] of sides) {
            const k0 = Math.floor(sh) - 1, k1 = Math.ceil(sh + H / u) + 1;
            for (let k = k0; k <= k1; k++) {
                // horocycles: tangent to the edge at k + p/q
                for (const [x, q] of halfPlane.cusps) {
                    const Y = (k + x - sh) * u;
                    for (let l = 0; l < 3; l++) {
                        const r = 0.5 * u * levels[l] / (q * q);
                        if (r < 1.2 || Y + r < 0 || Y - r > H) continue;
                        horo[l].push(x0 + sg * r, Y, r);
                    }
                }
                // geodesics: half-circles between Farey neighbours, facing the page
                for (const [a, b, bd] of halfPlane.edges) {
                    const r = 0.5 * u * (b - a);
                    if (r < 1.5) continue;
                    const Y = (k + (a + b) / 2 - sh) * u;
                    if (Y + r < 0 || Y - r > H) continue;
                    geo[bd <= 2 ? 0 : (bd <= 12 ? 1 : 2)].push(x0, Y, r, sg);
                }
                // and the lines from each integer to infinity
                const Yk = (k - sh) * u;
                if (Yk >= -2 && Yk <= H + 2) geo[0].push(x0, Yk, -1, sg);
            }
        }
        for (let l = 0; l < 3; l++) {
            ctx.beginPath();
            const L = horo[l];
            for (let n = 0; n < L.length; n += 3) { ctx.moveTo(L[n] + L[n + 2], L[n + 1]); ctx.arc(L[n], L[n + 1], L[n + 2], 0, TAU); }
            ctx.strokeStyle = colors[0];
            ctx.globalAlpha = [0.5, 0.36, 0.24][l];
            ctx.lineWidth = l === 0 ? 1.1 : 0.85;
            ctx.stroke();
        }
        for (let g = 0; g < 3; g++) {
            ctx.beginPath();
            const L = geo[g];
            for (let n = 0; n < L.length; n += 4) {
                const x0 = L[n], Y = L[n + 1], r = L[n + 2], sg = L[n + 3];
                if (r < 0) { ctx.moveTo(x0, Y); ctx.lineTo(x0 + sg * W / 2, Y); continue; }
                const a0 = sg > 0 ? -Math.PI / 2 : Math.PI / 2;
                ctx.moveTo(x0 + r * Math.cos(a0), Y + r * Math.sin(a0));
                ctx.arc(x0, Y, r, a0, a0 + Math.PI);
            }
            ctx.strokeStyle = colors[1];
            ctx.globalAlpha = [0.5, 0.36, 0.22][g];
            ctx.lineWidth = g === 0 ? 1.1 : 0.85;
            ctx.stroke();
        }
    }

    // The Lorentz model: the hyperboloid x0^2 - x1^2 - x2^2 = 1, x0 > 0, with
    // <x, y> = x0 y0 - x1 y1 - x2 y2. The cusps of the Farey tessellation are
    // null vectors L; with the right lengths the Ford horocycles are
    // {x : <x, L> = 1}, and two are tangent exactly when <L, L'> = 2, that is
    // when the cusps are Farey neighbours. Reflecting in the edge AB takes the
    // opposite cusp O to 2(A + B) - O: Farey's mediant, on the light cone.
    // The edge AB is the hyperbola (e^s A + e^-s B) / 2 and each horocycle the
    // parabola h m + (1 + t^2) / (2h) L + t e: on the hyperboloid every curve
    // of the picture is a conic.
    // D levels of Farey, `levels` horocycles per cusp `delta` apart, N samples
    // per curve; geoGroup(depth) and the horocycle level set the stroke groups.
    function buildLorentz(D, levels, delta, N, geoGroup) {
        const h0 = Math.sqrt(3) / 2;
        const start = [0, 1, 2].map(k => {
            const a = Math.PI / 2 + k * TAU / 3;
            return [1 / h0, Math.cos(a) / h0, Math.sin(a) / h0];   // pairwise <,> = 2
        });
        const cusps = start.slice(), edges = [];
        const rec = (A, B, O, depth) => {
            edges.push([A, B, depth]);
            if (depth === D) return;
            const G = [0, 1, 2].map(j => 2 * (A[j] + B[j]) - O[j]);
            cusps.push(G);
            rec(A, G, B, depth + 1); rec(G, B, A, depth + 1);
        };
        rec(start[0], start[1], start[2], 0); rec(start[1], start[2], start[0], 0); rec(start[2], start[0], start[1], 0);
        const geo = edges.map(([A, B, depth]) => {
            const pts = new Float64Array(3 * N);
            for (let i = 0; i < N; i++) {
                const s = -6 + 12 * i / (N - 1), a = Math.exp(s) / 2, b = Math.exp(-s) / 2;
                for (let j = 0; j < 3; j++) pts[3 * i + j] = a * A[j] + b * B[j];
            }
            return { pts, group: geoGroup(depth) };
        });
        const horo = [];
        for (const L of cusps) {
            const lam = L[0], ca = L[1] / lam, sa = L[2] / lam;
            const m = [1 / (2 * lam), -ca / (2 * lam), -sa / (2 * lam)], e = [0, -sa, ca];
            for (let k = 0; k < levels; k++) {
                const h = Math.exp(-delta * k), pts = new Float64Array(3 * N);
                for (let i = 0; i < N; i++) {
                    const t = Math.sinh(-4 + 8 * i / (N - 1)), q = (1 + t * t) / (2 * h);
                    for (let j = 0; j < 3; j++) pts[3 * i + j] = h * m[j] + q * L[j] + t * e[j];
                }
                horo.push({ pts, group: k });
            }
        }
        return { geo, horo, cusps, edges };
    }
    const lorentz = buildLorentz(6, 3, 0.9, 81, depth => (depth <= 1 ? 1 : 0));

    // Polylines of points on the hyperboloid through a projection that
    // returns screen [X, Y], or null where the curve should break.
    function strokeLorentz(ctx, curves, project, nGroups, color, alphas, widths, W, H) {
        const out = [0, 0], m = 40;
        // which side of the screen a point is beyond (bits), to skip segments wholly off it
        const side = (x, y) => (W === undefined ? 0 :
            (x < -m ? 1 : 0) | (x > W + m ? 2 : 0) | (y < -m ? 4 : 0) | (y > H + m ? 8 : 0));
        for (let g = 0; g < nGroups; g++) {
            ctx.beginPath();
            for (const C of curves) {
                if (C.group !== g) continue;
                let pen = false, px = 0, py = 0, ps = 0;
                for (let i = 0; i < C.pts.length; i += 3) {
                    if (!project(C.pts[i], C.pts[i + 1], C.pts[i + 2], out) || Math.abs(out[0]) > 1e5 || Math.abs(out[1]) > 1e5) { pen = false; continue; }
                    const sd = side(out[0], out[1]);
                    if (pen && (sd & ps) === 0) {
                        ctx.moveTo(px, py); ctx.lineTo(out[0], out[1]);
                    }
                    pen = true; px = out[0]; py = out[1]; ps = sd;
                }
            }
            ctx.strokeStyle = color; ctx.globalAlpha = alphas[g]; ctx.lineWidth = widths[g];
            ctx.stroke();
        }
    }

    // p) The hyperboloid seen from a point sliding along its axis, (c, 0, 0):
    //    from c = 0 it is the Klein disk (geodesics straight, horocycles
    //    ellipses), from c = -1 the Poincaré disk (all circles), and as c goes
    //    to -infinity the Gans plane (hyperbolas and parabolas), which fills
    //    the page. ?shape=0 Klein, 0.32 Poincaré, 1 nearly Gans.
    function viewpoint(t, P) {
        let v = 0.5 - 0.5 * Math.cos(0.05 * t);
        v += (Math.max(0, Math.min(1, (P.dx + 1) / 2)) - v) * P.strength;
        if (fixedShape !== null) v = fixedShape;
        return -(Math.exp(v * Math.log(9)) - 1);          // 0 .. -8; -1 at v = log 2 / log 9
    }
    function drawLorentzViews(ctx, W, H, t, P, colors) {
        const F = diskFrame(W, H);
        const c = viewpoint(t, P), scale = F.R * Math.max(1, (1 - c) / 2);
        const phi = 0.012 * t, cs = Math.cos(phi), sn = Math.sin(phi);
        const project = (x0, x1, x2, out) => {
            const d = x0 - c;
            out[0] = F.ox + scale * (x1 * cs - x2 * sn) / d;
            out[1] = F.oy + scale * (x1 * sn + x2 * cs) / d;
            return true;
        };
        strokeLorentz(ctx, lorentz.horo, project, 3, colors[0], [0.5, 0.36, 0.24], [1.1, 0.85, 0.8], W, H);
        strokeLorentz(ctx, lorentz.geo, project, 2, colors[1], [0.36, 0.55], [0.85, 1.2], W, H);
    }

    // o) The hyperboloid itself in perspective, cut at x0 = 5, the camera
    //    going slowly round it; the pointer tilts the camera.
    const lorentzRim = (() => {
        const N = 181, pts = new Float64Array(3 * N), r = Math.sqrt(24);
        for (let i = 0; i < N; i++) { const a = TAU * i / (N - 1); pts[3 * i] = 5; pts[3 * i + 1] = r * Math.cos(a); pts[3 * i + 2] = r * Math.sin(a); }
        return [{ pts, group: 0 }];
    })();
    function drawLorentzBowl(ctx, W, H, t, P, colors) {
        const az = 0.03 * t + 0.6 * P.strength * P.dx;
        const el = 0.5 + 0.25 * P.strength * P.dy;             // elevation, radians
        const dist = 13, tz = 2.2;                               // target height (x0 - 1)
        const Cx = dist * Math.cos(el) * Math.cos(az), Cy = dist * Math.cos(el) * Math.sin(az), Cz = tz + dist * Math.sin(el);
        // camera frame: forward f, right r, up u
        let fx = -Cx, fy = -Cy, fz = tz - Cz; const fl = Math.hypot(fx, fy, fz); fx /= fl; fy /= fl; fz /= fl;
        let rx = fy, ry = -fx, rz = 0; const rl = Math.hypot(rx, ry); rx /= rl; ry /= rl;
        const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
        const focal = 1.25 * W;
        const project = (x0, x1, x2, out) => {
            if (x0 > 5) return false;
            const dx = x1 - Cx, dy = x2 - Cy, dz = (x0 - 1) - Cz;
            const z = dx * fx + dy * fy + dz * fz;
            if (z < 0.5) return false;
            out[0] = W / 2 + focal * (dx * rx + dy * ry + dz * rz) / z;
            out[1] = H * 0.42 - focal * (dx * ux + dy * uy + dz * uz) / z;
            return true;
        };
        strokeLorentz(ctx, lorentz.horo, project, 3, colors[0], [0.5, 0.36, 0.24], [1.1, 0.85, 0.8]);
        strokeLorentz(ctx, lorentz.geo, project, 2, colors[1], [0.36, 0.55], [0.85, 1.2]);
        strokeLorentz(ctx, lorentzRim, project, 1, colors[2], [0.5], [1]);
    }

    // q) (p) seen from a fixed point of the axis, the one where the boundary
    //    circle has just left the screen, deeper (seven levels of Farey, five
    //    horocycles per cusp), and moved like (k): a slow drift and a lean
    //    towards the pointer. In the Lorentz model the disk automorphism that
    //    takes the centre to a is the boost of rapidity 2 artanh|a| towards a,
    //    then a turn.
    const lorentzDeep = buildLorentz(7, 5, 0.7, 81, depth => (depth <= 1 ? 2 : (depth <= 3 ? 1 : 0)));
    function drawLorentzFixed(ctx, W, H, t, P, colors) {
        const F = diskFrame(W, H);
        const hd = 0.5 * Math.hypot(W, H);
        const scale = 1.03 * hd;                       // the boundary, just off screen
        const c = 1 - 2 * scale / F.R;                 // centre drawn at scale R / 2, as in (p)
        // the drift of (k), leaning towards the pointer
        let ax = 0.28 * Math.cos(0.04 * t), ay = 0.22 * Math.sin(0.03 * t);
        const tx = 0.45 * (P.x - F.ox) / hd, ty = 0.45 * (P.y - F.oy) / hd;
        ax += (tx - ax) * P.strength; ay += (ty - ay) * P.strength;
        const an = Math.min(Math.hypot(ax, ay), 0.9);
        const eta = 2 * Math.atanh(an), ch = Math.cosh(eta), sh = Math.sinh(eta);
        const ux = an > 1e-9 ? ax / Math.hypot(ax, ay) : 1, uy = an > 1e-9 ? ay / Math.hypot(ax, ay) : 0;
        const phi = 0.012 * t, cs = Math.cos(phi), sn = Math.sin(phi);
        const project = (x0, x1, x2, out) => {
            const par = ux * x1 + uy * x2;
            const y0 = ch * x0 + sh * par, dpar = sh * x0 + ch * par - par;
            const y1 = x1 + dpar * ux, y2 = x2 + dpar * uy;
            const d = y0 - c;
            out[0] = F.ox + scale * (y1 * cs - y2 * sn) / d;
            out[1] = F.oy + scale * (y1 * sn + y2 * cs) / d;
            return true;
        };
        strokeLorentz(ctx, lorentzDeep.horo, project, 5, colors[0], [0.5, 0.4, 0.32, 0.25, 0.18], [1.1, 0.9, 0.85, 0.8, 0.8], W, H);
        strokeLorentz(ctx, lorentzDeep.geo, project, 3, colors[1], [0.24, 0.36, 0.55], [0.8, 0.9, 1.2], W, H);
    }

    // what f, g and h show only changes when the curve is searched again
    const spiralStamp = (extra) => (W, H, t, P) => updateSpiral(W, H, t, P, extra).version;

    const MOTIFS = {
        none: { label: 'cap', draw: null },
        a: { label: 'a · geodèsiques de Farey', draw: drawGeodesics, fps: 30 },
        b: { label: 'b · tessel·lació {7,3}', draw: drawTiling, fps: 30 },
        c: { label: 'c · cercles hiperbòlics', draw: drawDistance, fps: 30 },
        d: { label: 'd · equipotencials de Julia', draw: drawJulia, fps: 20 },
        e: { label: 'e · fractal hiperbòlic', draw: drawNecklace, fps: 24 },
        f: { label: 'f · espirals kleinianes', draw: drawSpirals, fps: 20, prepare: spiralStamp('') },
        g: { label: 'g · espirals amb corbes de nivell', draw: drawSpiralLevels, fps: 20, prepare: spiralStamp('levels') },
        h: { label: 'h · espirals amb línies hiperbòliques', draw: drawSpiralLines, fps: 20, prepare: spiralStamp('lines') },
        i: { label: 'i · Farey i Julia', draw: drawFareyJulia, fps: 24 },
        j: { label: 'j · Farey a fora d’un Julia', draw: drawBottcher, fps: 20, prepare: (W, H, t, P) => updateBottcher(W, H, t, P).version },
        k: { label: 'k · temps d’escapament modular', draw: drawModular, fps: 30 },
        l: { label: 'l · corba kleiniana escassa', draw: drawSparseKleinian, fps: 20, prepare: spiralStamp('sparse') },
        m: { label: 'm · temps d’escapament modular, semiplà', draw: drawHalfPlane, fps: 30 },
        q: { label: 'q · Lorentz, vora fora de la pantalla', draw: drawLorentzFixed, fps: 30 },
        p: { label: 'p · Lorentz, punt de vista mòbil', draw: drawLorentzViews, fps: 30 },
        o: { label: 'o · Lorentz en perspectiva', draw: drawLorentzBowl, fps: 30 }
    };
    // the rest stay reachable with ?motif=<letter>, out of the cycle
    const MOTIF_KEYS = ['none', 'q', 'p', 'm'];
    const PALETTE_KEYS = Object.keys(PALETTES);

    // ------------------------------------------------------------------- state
    const params = new URLSearchParams(location.search);
    const state = {
        motif: MOTIFS[params.get('motif')] ? params.get('motif') : 'q',
        palette: PALETTES[params.get('palette')] ? params.get('palette') : 'actual'
    };

    const style = document.createElement('style');
    style.id = 'prototype-palette';
    document.head.appendChild(style);

    const canvas = document.createElement('canvas');
    canvas.setAttribute('aria-hidden', 'true');
    canvas.style.cssText = 'position:fixed;inset:0;width:100vw;height:100vh;z-index:-1;pointer-events:none;';
    document.body.prepend(canvas);
    const ctx = canvas.getContext('2d');

    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
    const pointer = { x: 0, y: 0, dx: 0, dy: 0, active: false, strength: 0 };
    let W = 0, H = 0, raf = 0, last = 0;
    const T0 = 40; // seconds: the still frame shown with reduced motion

    function colors() {
        const theme = document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
        const p = PALETTES[state.palette][theme];
        return ELEMENTS.map(e => p[e][0]);
    }

    function resize() {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        W = window.innerWidth; H = window.innerHeight;
        canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.lineJoin = 'round'; ctx.lineCap = 'round';
        lastStamp = '';   // a resized canvas is blank: paint it again
    }

    // Fade the drawing where the text column is, so it stays readable.
    function maskColumn() {
        ctx.globalCompositeOperation = 'destination-out';
        ctx.globalAlpha = 1;
        if (W < 600) {
            ctx.fillStyle = 'rgba(0,0,0,0.9)';
            ctx.fillRect(0, 0, W, H);
        } else {
            const half = Math.min(440, W / 2), ramp = 90;
            const x0 = W / 2 - half - ramp, x1 = W / 2 + half + ramp;
            const grad = ctx.createLinearGradient(x0, 0, x1, 0);
            const f = ramp / (x1 - x0);
            grad.addColorStop(0, 'rgba(0,0,0,0)');
            grad.addColorStop(f, 'rgba(0,0,0,0.94)');
            grad.addColorStop(1 - f, 'rgba(0,0,0,0.94)');
            grad.addColorStop(1, 'rgba(0,0,0,0)');
            ctx.fillStyle = grad;
            ctx.fillRect(x0, 0, x1 - x0, H);
        }
        ctx.globalCompositeOperation = 'source-over';
    }

    let lastStamp = '';
    function render(t) {
        const m0 = MOTIFS[state.motif];
        if (m0.prepare) {
            const F0 = diskFrame(W, H);
            pointer.dx = (pointer.x - F0.ox) / F0.R; pointer.dy = (pointer.y - F0.oy) / F0.R;
            const stamp = [state.motif, m0.prepare(W, H, t, pointer), W, H, colors().join()].join('|');
            if (stamp === lastStamp) return;
            lastStamp = stamp;
        } else {
            lastStamp = '';
        }
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        const dpr = canvas.width / W;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        const m = MOTIFS[state.motif];
        if (!m.draw) return;
        const F = diskFrame(W, H);
        pointer.dx = (pointer.x - F.ox) / F.R; pointer.dy = (pointer.y - F.oy) / F.R;
        m.draw(ctx, W, H, t, pointer, colors());
        ctx.globalAlpha = 1;
        maskColumn();
    }

    function frame(ts) {
        raf = requestAnimationFrame(frame);
        const fps = MOTIFS[state.motif].fps || 30;
        if (ts - last < 1000 / fps - 4) return;
        last = ts;
        pointer.strength += ((pointer.active ? 1 : 0) - pointer.strength) * 0.04;
        render(T0 + ts / 1000);
    }

    function restart() {
        cancelAnimationFrame(raf); raf = 0;
        if (reduce.matches || document.hidden || !MOTIFS[state.motif].draw) render(T0);
        else raf = requestAnimationFrame(frame);
    }

    function apply() {
        style.textContent = paletteCss(PALETTES[state.palette]);
        const url = new URL(location.href);
        url.searchParams.set('motif', state.motif);
        url.searchParams.set('palette', state.palette);
        history.replaceState(null, '', url);
        updateBar();
        restart();
    }

    // ------------------------------------------------------------ switcher bar
    const bar = document.createElement('div');
    bar.id = 'prototype-bar';
    bar.style.cssText = 'position:fixed;left:50%;bottom:16px;transform:translateX(-50%);z-index:3000;' +
        'display:flex;align-items:center;gap:6px;padding:6px 12px;border-radius:999px;' +
        'background:#111;color:#f5f5f5;font:12px/1.4 "Fira Code",ui-monospace,monospace;' +
        'box-shadow:0 4px 18px rgba(0,0,0,.35);white-space:nowrap;border:1px solid rgba(255,255,255,.2);' +
        'max-width:calc(100vw - 16px);overflow-x:auto;box-sizing:border-box;';
    const btn = (txt, fn, title) => {
        const b = document.createElement('button');
        b.textContent = txt; b.title = title;
        b.style.cssText = 'background:none;border:0;color:inherit;font:inherit;cursor:pointer;padding:2px 6px;';
        b.addEventListener('click', fn);
        return b;
    };
    const motifLabel = document.createElement('span');
    const paletteLabel = document.createElement('span');
    const swatches = document.createElement('span');
    swatches.style.cssText = 'display:inline-flex;gap:3px;margin-left:4px;';
    const sep = document.createElement('span'); sep.textContent = '|'; sep.style.opacity = '.4';
    const cycle = (keys, cur, d) => keys[(keys.indexOf(cur) + d + keys.length) % keys.length];
    const stepMotif = (d) => { state.motif = cycle(MOTIF_KEYS, state.motif, d); apply(); };
    const stepPalette = (d) => { state.palette = cycle(PALETTE_KEYS, state.palette, d); apply(); };
    bar.append(btn('‹', () => stepMotif(-1), 'motiu anterior (←)'), motifLabel, btn('›', () => stepMotif(1), 'motiu següent (→)'),
        sep, btn('‹', () => stepPalette(-1), 'paleta anterior'), paletteLabel, swatches, btn('›', () => stepPalette(1), 'paleta següent (P)'));

    function updateBar() {
        motifLabel.textContent = 'motiu ' + MOTIFS[state.motif].label;
        paletteLabel.textContent = 'paleta ' + PALETTES[state.palette].label;
        swatches.innerHTML = '';
        for (const c of colors()) {
            const s = document.createElement('span');
            s.style.cssText = `width:10px;height:10px;border-radius:50%;background:${c};display:inline-block;`;
            swatches.appendChild(s);
        }
    }

    if (location.hostname !== 'alex-pv01.github.io') document.body.appendChild(bar);

    // ------------------------------------------------------------------ events
    document.addEventListener('keydown', (e) => {
        if (e.target.closest && e.target.closest('input, textarea, [contenteditable]')) return;
        if (e.altKey || e.ctrlKey || e.metaKey) return;
        if (e.key === 'ArrowRight') stepMotif(1);
        else if (e.key === 'ArrowLeft') stepMotif(-1);
        else if (e.key === 'p' || e.key === 'P') stepPalette(1);
    });
    // keep the choice when moving between pages
    document.addEventListener('click', (e) => {
        const a = e.target.closest && e.target.closest('a[href]');
        if (!a) return;
        const url = new URL(a.href, location.href);
        if (url.origin !== location.origin || !/(\.html|\/)$/.test(url.pathname)) return;
        url.searchParams.set('motif', state.motif);
        url.searchParams.set('palette', state.palette);
        a.href = url.toString();
    }, true);
    window.addEventListener('pointermove', (e) => {
        pointer.x = e.clientX; pointer.y = e.clientY; pointer.active = true;
    }, { passive: true });
    document.documentElement.addEventListener('pointerleave', () => { pointer.active = false; });
    window.addEventListener('resize', () => { resize(); restart(); }, { passive: true });
    document.addEventListener('visibilitychange', restart);
    reduce.addEventListener('change', restart);
    new MutationObserver(() => { updateBar(); restart(); })
        .observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

    resize();
    apply();
})();
