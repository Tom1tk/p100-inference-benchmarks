/* p5-nemotron-stock — ice fishing mini-game.
   All logic is self-contained in this file: canvas rendering, physics,
   spawning, catching, collection, scoring and input handling. */
(function () {
  'use strict';

  var canvas = document.getElementById('game');
  if (!canvas || !canvas.getContext) { return; }
  var ctx = canvas.getContext('2d');

  /* ---------- constants ---------- */
  var W = 520, H = 420;
  var DPR = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(W * DPR);
  canvas.height = Math.round(H * DPR);
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);

  var ICE_TOP = 70;                  // ice surface (fish are collected at this layer)
  var HOLE_X = 230;                  // hole under the rod tip
  var ROD_BASE = { x: 52, y: H - 10 };
  var ROD_TIP = { x: HOLE_X, y: 36 };
  var HOOK_SIZE = 28;                // physics height of the hook emoji
  var HOOK_START_Y = 112;            // hook starts hanging in the water
  var HOOK_MIN_Y = ICE_TOP - HOOK_SIZE; // hook bottom rests on the ice surface
  var FALL_SPEED = 34;               // slow sink by default
  var REEL_SPEED = 128;              // reeling speed while held
  var BOTTOM_LIMIT = H - 40;         // hook rests near the bottom
  var FISH_SIZE = 26;
  var MAX_FISH = 12;
  var FISH_TYPES = ['🐟', '🐠', '🐡', '🦐', '🦑'];

  /* ---------- state ---------- */
  var hook = { x: HOLE_X, y: HOOK_START_Y, caught: null };
  var held = false;
  var score = 0;
  var fishes = [];
  var particles = [];
  var nextFishTimer = 1.4;
  var time = 0;
  var last = performance.now();

  var sparkles = [];
  for (var i = 0; i < 14; i++) {
    sparkles.push({
      x: Math.random() * W,
      y: 12 + Math.random() * (ICE_TOP - 24),
      p: Math.random() * Math.PI * 2
    });
  }

  /* ---------- helpers ---------- */
  function randomDepth() {
    return ICE_TOP + 36 + Math.random() * (BOTTOM_LIMIT - ICE_TOP - 66);
  }

  function spawnFish() {
    if (fishes.length >= MAX_FISH) { return; }
    var scale = 0.72 + Math.random() * 0.55;
    fishes.push({
      x: -42,
      y: randomDepth(),
      vx: 26 + Math.random() * 52,
      type: FISH_TYPES[(Math.random() * FISH_TYPES.length) | 0],
      scale: scale,
      size: FISH_SIZE * scale,
      phase: Math.random() * Math.PI * 2
    });
  }

  function burst(x, y, emoji) {
    for (var i = 0; i < 9; i++) {
      var a = Math.random() * Math.PI * 2;
      var sp = 35 + Math.random() * 85;
      particles.push({
        x: x, y: y,
        vx: Math.cos(a) * sp,
        vy: Math.sin(a) * sp - 30,
        life: 0,
        max: 0.45 + Math.random() * 0.35,
        emoji: emoji,
        scale: 0.55 + Math.random() * 0.45
      });
    }
  }

  function roundRect(x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  /* ---------- input (mouse + touch, mutually exclusive states) ---------- */
  canvas.addEventListener('pointerdown', function (e) {
    held = true;
    e.preventDefault();
    if (canvas.setPointerCapture) {
      try { canvas.setPointerCapture(e.pointerId); } catch (err) {}
    }
  });
  function releaseHook() { held = false; }
  canvas.addEventListener('pointerup', releaseHook);
  canvas.addEventListener('pointercancel', releaseHook);
  window.addEventListener('blur', releaseHook);
  document.addEventListener('visibilitychange', function () {
    last = performance.now();
  });

  /* ---------- update (physics, spawn, catch, score) ---------- */
  function update(dt) {
    time += dt;

    if (held) {
      hook.y -= REEL_SPEED * dt;
      if (hook.y < HOOK_MIN_Y) { hook.y = HOOK_MIN_Y; }
      if (hook.caught) {
        var caught = hook.caught;
        caught.x = hook.x;
        caught.y = hook.y + 32;   // follows the hook as it is reeled up
        caught.phase += dt * 5;
        if (hook.y <= HOOK_MIN_Y + 0.5) {
          collectFish(caught);
        }
      }
    } else {
      hook.y += FALL_SPEED * dt;
      if (hook.y > BOTTOM_LIMIT) { hook.y = BOTTOM_LIMIT; }
      hook.caught = null;          // releasing drops a caught fish
    }

    // fish swim left -> right; catch on overlap
    for (var i = fishes.length - 1; i >= 0; i--) {
      var f = fishes[i];
      f.phase += dt * 5;
      f.x += f.vx * dt;
      if (f.x > W + 44) { fishes.splice(i, 1); continue; }

      var hookCenterY = hook.y + HOOK_SIZE / 2;
      if (Math.abs(f.x - hook.x) < 32 && Math.abs(f.y - hookCenterY) < 28) {
        hook.caught = f;
        f.x = hook.x;
        f.y = hook.y + 32;
        fishes.splice(i, 1);
        continue;
      }
    }

    // fish spawn timer
    nextFishTimer -= dt;
    if (nextFishTimer <= 0) {
      spawnFish();
      nextFishTimer = 1.1 + Math.random() * 2.2;
    }

    // splash particles
    for (var j = particles.length - 1; j >= 0; j--) {
      var p = particles[j];
      p.life += dt;
      if (p.life >= p.max) { particles.splice(j, 1); continue; }
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.vy += 170 * dt;
    }
  }

  function collectFish(f) {
    score += 1;
    var live = document.getElementById('gameScore');
    if (live) { live.textContent = 'Score: ' + score; }
    burst(HOLE_X, ICE_TOP - 4, '💦');
    hook.caught = null;
  }

  /* ---------- draw ---------- */
  function drawFish(f) {
    var x = f.x;
    var y = f.y + Math.sin(f.phase) * 2;
    var size = f.size;
    ctx.save();
    ctx.font = Math.round(size) + 'px serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.globalAlpha = 0.95;
    ctx.fillStyle = 'rgba(0, 0, 0, 0.25)';
    ctx.fillText(f.type, x + 2, y + 3);
    ctx.fillStyle = '#f4f7ff';
    ctx.fillText(f.type, x, y);
    ctx.restore();
  }

  function draw() {
    /* water */
    var wg = ctx.createLinearGradient(0, ICE_TOP, 0, H);
    wg.addColorStop(0, '#0d4768');
    wg.addColorStop(1, '#03101c');
    ctx.fillStyle = wg;
    ctx.fillRect(0, ICE_TOP, W, H - ICE_TOP);

    /* ice layer */
    var ig = ctx.createLinearGradient(0, 0, 0, ICE_TOP);
    ig.addColorStop(0, '#ffffff');
    ig.addColorStop(1, '#d8edf8');
    ctx.fillStyle = ig;
    ctx.fillRect(0, 0, W, ICE_TOP);

    /* sparkles on the ice */
    ctx.save();
    ctx.font = '13px serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (var s = 0; s < sparkles.length; s++) {
      var sp = sparkles[s];
      ctx.globalAlpha = 0.35 + Math.sin(time * 2 + sp.p) * 0.3;
      ctx.fillText('❄', sp.x, sp.y);
    }
    ctx.restore();

    /* fishing hole */
    ctx.save();
    ctx.beginPath();
    ctx.ellipse(HOLE_X, ICE_TOP + 5, 34, 11, 0, 0, Math.PI * 2);
    ctx.fillStyle = '#06202e';
    ctx.fill();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.5)';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.restore();

    /* fisher standing on the ice */
    ctx.save();
    ctx.font = '26px serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('🧑‍🎣', 122, 40);
    ctx.restore();

    /* visible score counter */
    var label = 'Score: ' + score;
    ctx.save();
    ctx.font = '700 15px "JetBrains Mono", ui-monospace, monospace';
    var tw = ctx.measureText(label).width;
    ctx.fillStyle = 'rgba(4, 12, 20, 0.66)';
    ctx.strokeStyle = 'rgba(198, 255, 61, 0.4)';
    ctx.lineWidth = 1;
    roundRect(W - tw - 52, 12, tw + 30, 28, 9);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#c6ff3d';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, W - tw - 42, 26);
    ctx.restore();

    /* rod */
    ctx.save();
    ctx.strokeStyle = '#8a5a2b';
    ctx.lineWidth = 5;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(ROD_BASE.x, ROD_BASE.y);
    ctx.lineTo(ROD_TIP.x, ROD_TIP.y);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(ROD_BASE.x + 4, ROD_BASE.y, 8, 0, Math.PI * 2);
    ctx.fillStyle = '#26262e';
    ctx.fill();
    ctx.strokeStyle = '#9a9aa8';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.restore();

    /* caught fish follows the hook as it is reeled up */
    if (hook.caught) {
      drawFish(hook.caught);
    }

    /* hook line down through the hole */
    ctx.save();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.55)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(ROD_TIP.x, ROD_TIP.y + 2);
    ctx.lineTo(hook.x, hook.y + HOOK_SIZE);
    ctx.stroke();
    ctx.restore();

    /* hook */
    ctx.save();
    ctx.font = '28px serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('🪝', hook.x, hook.y + HOOK_SIZE / 2);
    ctx.restore();

    /* splash particles */
    for (var k = 0; k < particles.length; k++) {
      var pt = particles[k];
      var alpha = 1 - pt.life / pt.max;
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.font = Math.round(16 * pt.scale) + 'px serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(pt.emoji, pt.x, pt.y);
      ctx.restore();
    }

    /* control hint */
    ctx.save();
    ctx.font = '11px "JetBrains Mono", ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = 'rgba(214, 235, 255, 0.38)';
    ctx.fillText('Hold mouse / touch to reel up · Release to drop · reel fish to the ice to score', W / 2, H - 7);
    ctx.restore();
  }

  function frame(now) {
    var dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    update(dt);
    draw();
    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
})();
