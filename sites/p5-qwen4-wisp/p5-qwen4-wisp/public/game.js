/* ============================================================
 * p5-qwen4-wisp — ice fishing mini-game
 *
 * Self-contained: grabs #ice-fishing and animates it with rAF.
 *   · the hook hangs from the rod and sinks slowly by default
 *   · HOLD (mouse / touch / space) → the hook reels upward
 *   · RELEASE → the hook falls again (the two states are exclusive)
 *   · fish swim left → right at varying depths and speeds
 *   · touch a fish → it's hooked and follows the line
 *   · bring a hooked fish to the ice → collected, score +1
 * ============================================================ */
(function () {
  'use strict';

  var canvas = document.getElementById('ice-fishing');
  if (!canvas || !canvas.getContext) return;
  var ctx = canvas.getContext('2d');

  /* ---- scene geometry (logical px) ---- */
  var W = 640, H = 420;
  var dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  ctx.scale(dpr, dpr);

  var SNOW_H = 26;                  // snow strip across the very top
  var ICE_TOP = SNOW_H;
  var ICE_H = 34;
  var WATER_TOP = ICE_TOP + ICE_H;  // water surface
  var FLOOR = H - 18;               // lake bed
  var HOLE_X = W / 2;               // the ice hole — the hook's column
  var HOLE_HALF = 19;

  var HOOK_MIN = ICE_TOP + 8;       // fully reeled: the hook sits at the ice
  var HOOK_MAX = FLOOR - 10;        // resting on the lake bed
  var FALL_SPEED = 55;              // px/s — sinks slowly by default
  var REEL_SPEED = 150;             // px/s — reels up while held

  var FISH_EMOJI = ['\u{1F41F}', '\u{1F420}', '\u{1F421}', '\u{1F990}', '\u{1F991}', '\u{1F419}', '\u{1F980}'];
  var EMOJI_FONT = '"Noto Color Emoji","Apple Color Emoji","Segoe UI Emoji",sans-serif';

  /* ---- state ---- */
  var holding = false;
  var hookY = HOOK_MIN;
  var caught = null;   // fish object currently on the line, or null
  var score = 0;
  var scoreFlash = 0;
  var fishes = [];
  var bubbles = [];
  var popups = [];     // floating "+1" texts
  var t = 0, last = 0;

  function rand(a, b) { return a + Math.random() * (b - a); }

  function makeFish(x) {
    return {
      x: (x === undefined) ? rand(-160, -30) : x,
      y: rand(WATER_TOP + 26, FLOOR - 20),
      speed: rand(22, 78),
      size: Math.round(rand(20, 30)),
      emoji: FISH_EMOJI[(Math.random() * FISH_EMOJI.length) | 0],
      phase: rand(0, Math.PI * 2),
      caught: false
    };
  }

  var i;
  for (i = 0; i < 7; i++) fishes.push(makeFish(rand(-40, W - 60)));
  for (i = 0; i < 10; i++) bubbles.push({
    x: rand(10, W - 10), y: rand(WATER_TOP + 10, FLOOR),
    r: rand(1.5, 4), v: rand(8, 24)
  });

  /* ---- input: exactly one state at a time ---- */
  function press(e) { holding = true; if (e && e.cancelable) e.preventDefault(); }
  function release() { holding = false; }

  canvas.addEventListener('pointerdown', press);
  window.addEventListener('pointerup', release);
  window.addEventListener('pointercancel', release);
  window.addEventListener('blur', release);
  canvas.addEventListener('contextmenu', function (e) { e.preventDefault(); });
  window.addEventListener('keydown', function (e) {
    if (e.code !== 'Space' || e.repeat) return;
    var ae = document.activeElement;
    if (ae && (ae.tagName === 'INPUT' || ae.tagName === 'TEXTAREA')) return;
    holding = true;
    e.preventDefault();
  });
  window.addEventListener('keyup', function (e) { if (e.code === 'Space') release(); });

  /* ---- simulation ---- */
  function update(dt) {
    t += dt;

    /* hook: reel up while held, otherwise sink — mutually exclusive */
    if (holding) hookY -= REEL_SPEED * dt;
    else hookY += FALL_SPEED * dt;
    var reachedTop = hookY <= HOOK_MIN;
    hookY = Math.max(HOOK_MIN, Math.min(HOOK_MAX, hookY));

    /* collection: a hooked fish that reaches the ice is collected */
    if (reachedTop && caught) {
      score += 1;
      scoreFlash = 0.45;
      popups.push({ x: HOLE_X, y: ICE_TOP + 6, life: 1 });
      for (var c = 0; c < fishes.length; c++) {
        if (fishes[c] === caught) { fishes[c] = makeFish(); break; }
      }
      caught = null;
    }

    /* fish swim continuously left → right; the bare hook can snag one */
    for (var j = 0; j < fishes.length; j++) {
      var f = fishes[j];
      if (f.caught) continue;
      f.x += f.speed * dt;
      if (f.x > W + 40) fishes[j] = makeFish();  // respawn on the left
      if (!caught) {
        var fy = f.y + Math.sin(t * 2 + f.phase) * 3;
        var dx = f.x - HOLE_X, dy = fy - hookY;
        if (dx * dx + dy * dy < 24 * 24) { f.caught = true; caught = f; }
      }
    }

    /* ambient bubbles */
    for (var b = 0; b < bubbles.length; b++) {
      var bb = bubbles[b];
      bb.y -= bb.v * dt;
      if (bb.y < WATER_TOP + 6) { bb.y = FLOOR - 4; bb.x = rand(10, W - 10); }
    }

    /* +1 popups & score flash */
    if (scoreFlash > 0) scoreFlash -= dt;
    for (var p = popups.length - 1; p >= 0; p--) {
      popups[p].life -= dt * 0.9;
      popups[p].y -= 26 * dt;
      if (popups[p].life <= 0) popups.splice(p, 1);
    }
  }

  /* ---- rendering ---- */
  function emojiFont(px) { return px + 'px ' + EMOJI_FONT; }

  function draw() {
    ctx.clearRect(0, 0, W, H);

    /* water column */
    var wg = ctx.createLinearGradient(0, WATER_TOP, 0, FLOOR);
    wg.addColorStop(0, '#0e3a5e');
    wg.addColorStop(1, '#061c33');
    ctx.fillStyle = wg;
    ctx.fillRect(0, WATER_TOP, W, FLOOR - WATER_TOP);

    /* lake bed */
    var sg = ctx.createLinearGradient(0, FLOOR - 6, 0, H);
    sg.addColorStop(0, '#2b2440');
    sg.addColorStop(1, '#171230');
    ctx.fillStyle = sg;
    ctx.fillRect(0, FLOOR - 6, W, H - FLOOR + 6);

    /* bubbles */
    ctx.strokeStyle = 'rgba(160,220,255,.35)';
    ctx.lineWidth = 1;
    for (var b = 0; b < bubbles.length; b++) {
      ctx.beginPath();
      ctx.arc(bubbles[b].x, bubbles[b].y, bubbles[b].r, 0, Math.PI * 2);
      ctx.stroke();
    }

    /* ice band, split by the open hole */
    var ig = ctx.createLinearGradient(0, ICE_TOP, 0, WATER_TOP);
    ig.addColorStop(0, '#e2f4ff');
    ig.addColorStop(1, '#9fd4f2');
    ctx.fillStyle = ig;
    ctx.fillRect(0, ICE_TOP, HOLE_X - HOLE_HALF, ICE_H);
    ctx.fillRect(HOLE_X + HOLE_HALF, ICE_TOP, W - (HOLE_X + HOLE_HALF), ICE_H);
    /* dark water inside the hole */
    ctx.fillStyle = '#0c3050';
    ctx.fillRect(HOLE_X - HOLE_HALF, ICE_TOP, HOLE_HALF * 2, ICE_H);
    /* hole rims */
    ctx.strokeStyle = 'rgba(255,255,255,.75)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(HOLE_X - HOLE_HALF, ICE_TOP); ctx.lineTo(HOLE_X - HOLE_HALF, WATER_TOP);
    ctx.moveTo(HOLE_X + HOLE_HALF, ICE_TOP); ctx.lineTo(HOLE_X + HOLE_HALF, WATER_TOP);
    ctx.stroke();
    /* hairline cracks */
    ctx.strokeStyle = 'rgba(120,180,220,.5)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(60, ICE_TOP + 6);  ctx.lineTo(96, ICE_TOP + 16);
    ctx.moveTo(150, ICE_TOP + 20); ctx.lineTo(182, ICE_TOP + 10);
    ctx.moveTo(W - 230, ICE_TOP + 8); ctx.lineTo(W - 190, ICE_TOP + 22);
    ctx.stroke();

    /* snow strip across the top */
    ctx.fillStyle = '#f4fbff';
    ctx.fillRect(0, 0, W, SNOW_H);

    /* fish — most fish emoji face left, so flip them to swim rightward.
       drawn after the ice so a fish at the hole stays visible */
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (var j = 0; j < fishes.length; j++) {
      var f = fishes[j];
      var fx, fy, rot = 0;
      if (f.caught) {
        fx = HOLE_X + 8;
        fy = hookY + 16;
        rot = Math.sin(t * 6) * 0.25;
      } else {
        fx = f.x;
        fy = f.y + Math.sin(t * 2 + f.phase) * 3;
      }
      ctx.save();
      ctx.translate(fx, fy);
      ctx.rotate(rot);
      ctx.scale(-1, 1);
      ctx.font = emojiFont(f.size);
      ctx.fillText(f.emoji, 0, 0);
      ctx.restore();
    }

    /* fisher on the snow */
    ctx.font = emojiFont(26);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText('\u{1F9D9}', HOLE_X - 120, SNOW_H + 6);

    /* rod: fisher's hands → tip above the hole */
    ctx.strokeStyle = '#8a5a33';
    ctx.lineWidth = 3;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(HOLE_X - 108, SNOW_H - 6);
    ctx.lineTo(HOLE_X, 6);
    ctx.stroke();

    /* fishing line: rod tip → hook, through the hole */
    ctx.strokeStyle = 'rgba(230,245,255,.85)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(HOLE_X, 6);
    ctx.lineTo(HOLE_X, hookY);
    ctx.stroke();

    /* hook */
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = emojiFont(20);
    ctx.fillText('\u{1FA9D}', HOLE_X, hookY);

    /* score counter */
    var ss = scoreFlash > 0 ? 1.25 : 1;
    ctx.font = '700 ' + Math.round(16 * ss) + 'px ui-monospace, Menlo, Consolas, monospace';
    ctx.textAlign = 'right';
    ctx.fillStyle = '#123a5e';
    ctx.fillText('\u{1F41F} \u00D7 ' + score, W - 14, SNOW_H / 2 + 1);

    /* +1 popups */
    ctx.textAlign = 'center';
    for (var p = 0; p < popups.length; p++) {
      ctx.globalAlpha = Math.max(0, Math.min(1, popups[p].life));
      ctx.font = '800 18px ui-monospace, Menlo, Consolas, monospace';
      ctx.fillStyle = '#c2187e';
      ctx.fillText('+1', popups[p].x, popups[p].y);
    }
    ctx.globalAlpha = 1;
  }

  /* ---- main loop ---- */
  function frame(ts) {
    if (!last) last = ts;
    var dt = Math.min((ts - last) / 1000, 0.05);
    last = ts;
    update(dt);
    draw();
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
})();