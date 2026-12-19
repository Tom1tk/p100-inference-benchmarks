/* Ice Fishing mini-game for p5-glimmer-uncen
 * Self-contained: all game logic lives here, loaded from index.html
 * via <script src="game.js"></script> and served by Express static.
 *
 * Mechanics:
 *  - The hook falls slowly downward by default.
 *  - Holding the mouse button / touch (pointerdown) reels the hook up.
 *  - Releasing lets it fall again. The two states are mutually exclusive:
 *    `holding` is either true (reel up) or false (fall).
 *  - Fish swim left -> right at varying depths and speeds.
 *  - A fish touched by the hook is caught and follows the hook.
 *  - A caught fish reaching the ice layer is collected: score +1.
 *  - An empty hook stops at the ice when fully reeled, then falls on release. */
(function () {
  'use strict';

  var canvas, ctx;
  var W = 720, H = 400;
  var ICE_HEIGHT = 44;          // ice layer at the top of the pond
  var HOOK_X = 360;             // hook hangs from the rod, centred
  var MIN_HOOK_Y = ICE_HEIGHT + 16; // hook stops at the ice (fully reeled)
  var MAX_HOOK_Y = H - 28;      // hook stops at the bottom of the water

  var FALL_SPEED = 55;          // px/s downward (default)
  var REEL_SPEED = 185;         // px/s upward (while holding)
  var FISH_EMOJIS = ['🐟', '🐠', '🐡', '🦈'];
  var MAX_FISH = 6;

  var holding = false;          // true = reel up, false = fall (mutually exclusive)
  var hookY = 120;
  var caughtFish = null;
  var fish = [];
  var bubbles = [];
  var score = 0;
  var spawnTimer = 0;
  var scoreEl = null;
  var lastTime = null;

  function init() {
    canvas = document.getElementById('ice-fishing');
    if (!canvas) return;
    ctx = canvas.getContext('2d');
    W = canvas.width; H = canvas.height;
    MIN_HOOK_Y = ICE_HEIGHT + 16;
    MAX_HOOK_Y = H - 28;
    scoreEl = document.getElementById('fishing-score');

    // Hold to reel: mouse, touch, and pen all come through Pointer Events.
    canvas.addEventListener('pointerdown', function (e) {
      holding = true;
      if (canvas.setPointerCapture) {
        try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* noop */ }
      }
      e.preventDefault();
    });
    function release() { holding = false; }
    canvas.addEventListener('pointerup', release);
    canvas.addEventListener('pointercancel', release);
    canvas.addEventListener('pointerleave', release);

    // Touch fallback for older browsers (pointer events cover modern ones).
    canvas.addEventListener('touchstart', function (e) { holding = true; e.preventDefault(); }, { passive: false });
    canvas.addEventListener('touchend', function (e) { holding = false; e.preventDefault(); }, { passive: false });
    canvas.addEventListener('touchcancel', function () { holding = false; });

    // Spacebar also holds the reel, for keyboard players.
    document.addEventListener('keydown', function (e) {
      if (e.code === 'Space' && !e.repeat) { holding = true; e.preventDefault(); }
    });
    document.addEventListener('keyup', function (e) {
      if (e.code === 'Space') { holding = false; e.preventDefault(); }
    });

    // A few starter fish so the pond is alive immediately.
    for (var i = 0; i < 3; i++) spawnFish(-80 - i * 200);

    requestAnimationFrame(loop);
  }

  function spawnFish(x) {
    if (fish.length >= MAX_FISH && x === undefined) return;
    fish.push({
      x: x !== undefined ? x : -40,
      y: ICE_HEIGHT + 34 + Math.random() * (H - ICE_HEIGHT - 70),
      speed: 40 + Math.random() * 80,   // px/s, left -> right
      emoji: FISH_EMOJIS[Math.floor(Math.random() * FISH_EMOJIS.length)],
      caught: false
    });
  }

  function setScore(n) {
    score = n;
    if (scoreEl) scoreEl.textContent = String(score);
  }

  function loop(time) {
    var dt = lastTime === null ? 0.016 : Math.min((time - lastTime) / 1000, 0.05);
    lastTime = time;
    update(dt);
    draw();
    requestAnimationFrame(loop);
  }

  function update(dt) {
    // --- hook: reel up while holding, otherwise fall (mutually exclusive) ---
    if (holding) {
      hookY -= REEL_SPEED * dt;
    } else {
      hookY += FALL_SPEED * dt;
    }
    if (hookY < MIN_HOOK_Y) hookY = MIN_HOOK_Y;   // stops at the ice, fully reeled
    if (hookY > MAX_HOOK_Y) hookY = MAX_HOOK_Y;

    // --- caught fish follows the hook, up or down ---
    if (caughtFish) {
      caughtFish.x = HOOK_X;
      caughtFish.y = hookY + 26;
      // Reaching the ice layer: collect it.
      if (hookY <= MIN_HOOK_Y) {
        fish = fish.filter(function (f) { return f !== caughtFish; });
        caughtFish = null;
        setScore(score + 1);
      }
    }

    // --- free fish swim left -> right ---
    for (var i = fish.length - 1; i >= 0; i--) {
      var f = fish[i];
      if (f.caught) continue;
      f.x += f.speed * dt;
      if (f.x > W + 45) fish.splice(i, 1);
    }

    // --- catch: hook touches a fish ---
    if (!caughtFish) {
      for (var j = 0; j < fish.length; j++) {
        var g = fish[j];
        var dx = g.x - HOOK_X, dy = g.y - hookY;
        if (dx * dx + dy * dy < 30 * 30) {
          g.caught = true;
          caughtFish = g;
          break;
        }
      }
    }

    // --- spawn fish continuously ---
    spawnTimer -= dt;
    if (spawnTimer <= 0) {
      spawnTimer = 0.9 + Math.random() * 1.1;
      spawnFish();
    }

    // --- bubbles drifting up ---
    if (Math.random() < 0.12) {
      bubbles.push({ x: Math.random() * W, y: H + 8, r: 2 + Math.random() * 4, speed: 18 + Math.random() * 22 });
    }
    for (var b = bubbles.length - 1; b >= 0; b--) {
      bubbles[b].y -= bubbles[b].speed * dt;
      if (bubbles[b].y < ICE_HEIGHT + 4) bubbles.splice(b, 1);
    }
  }

  function draw() {
    // Water
    var grad = ctx.createLinearGradient(0, ICE_HEIGHT, 0, H);
    grad.addColorStop(0, '#1a7fb8');
    grad.addColorStop(0.5, '#14639c');
    grad.addColorStop(1, '#0b3d6e');
    ctx.fillStyle = grad;
    ctx.fillRect(0, ICE_HEIGHT, W, H - ICE_HEIGHT);

    // Bubbles
    ctx.fillStyle = 'rgba(255,255,255,0.35)';
    bubbles.forEach(function (b) {
      ctx.beginPath(); ctx.arc(b.x, b.y, b.r, 0, Math.PI * 2); ctx.fill();
    });

    // Fish (emojis)
    ctx.font = '30px "Segoe UI Emoji", "Apple Color Emoji", "Noto Color Emoji", sans-serif';
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    fish.forEach(function (f) { ctx.fillText(f.emoji, f.x, f.y); });

    // Ice layer
    var iceGrad = ctx.createLinearGradient(0, 0, 0, ICE_HEIGHT);
    iceGrad.addColorStop(0, '#ffffff');
    iceGrad.addColorStop(1, '#bfe6ff');
    ctx.fillStyle = iceGrad;
    ctx.fillRect(0, 0, W, ICE_HEIGHT);
    ctx.strokeStyle = 'rgba(255,255,255,0.8)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(120, 14); ctx.lineTo(160, 26); ctx.lineTo(150, 38); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(520, 12); ctx.lineTo(560, 24); ctx.stroke();

    // Ice hole under the hook
    ctx.fillStyle = '#0b3d6e';
    ctx.beginPath(); ctx.ellipse(HOOK_X, ICE_HEIGHT, 26, 7, 0, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#ffffff'; ctx.stroke();

    // Rod: from the fisher to the hook
    ctx.strokeStyle = '#5b3a1e';
    ctx.lineWidth = 4; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(78, 30); ctx.lineTo(HOOK_X, hookY - 14); ctx.stroke();
    // Line from rod tip to hook
    ctx.strokeStyle = 'rgba(255,255,255,0.85)';
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(HOOK_X, hookY - 14); ctx.lineTo(HOOK_X, hookY); ctx.stroke();

    // Hook (emoji) and fisher (emoji)
    ctx.font = '30px "Segoe UI Emoji", "Apple Color Emoji", "Noto Color Emoji", sans-serif';
    ctx.fillText('🪝', HOOK_X, hookY);
    ctx.font = '36px "Segoe UI Emoji", "Apple Color Emoji", "Noto Color Emoji", sans-serif';
    ctx.fillText('🎣', 52, 26);

    // Score, drawn on the canvas as well as in the HTML counter above it
    ctx.font = 'bold 20px ui-monospace, Menlo, Consolas, monospace';
    ctx.textAlign = 'right';
    ctx.fillStyle = '#ffffff';
    ctx.fillText('Score: ' + score, W - 16, 24);
    ctx.textAlign = 'center';

    // Hint while the hook is dropping
    if (!holding && !caughtFish) {
      ctx.font = '13px ui-monospace, Menlo, Consolas, monospace';
      ctx.fillStyle = 'rgba(255,255,255,0.75)';
      ctx.fillText('hold mouse / touch to reel up', W / 2, H - 14);
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
