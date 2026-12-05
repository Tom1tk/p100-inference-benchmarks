/* p5-qwen4-junk — ice fishing mini-game
 * All game logic lives here; index.html provides the <canvas> and loads
 * this file with <script src="game.js">.
 *
 * Mechanics:
 *  - the hook hangs from the rod and falls slowly by default
 *  - holding mouse/touch reels it up; releasing lets it fall (mutually exclusive)
 *  - fish swim left -> right at varying depths and speeds
 *  - touching a fish catches it; it follows the hook
 *  - reeling a caught fish to the ice collects it: +1 score
 *  - an empty hook simply stops at the ice and resumes falling on release
 */
(function () {
  "use strict";

  var canvas = document.getElementById("icefishing");
  if (!canvas || !canvas.getContext) return;
  var ctx = canvas.getContext("2d");

  /* ---------- board geometry (logical pixels) ---------- */
  var W = 640, H = 400;
  var SKY_H = 34;                    // night-sky strip
  var ICE_H = 28;                    // ice thickness
  var ICE_TOP = SKY_H;               // surface the fisher stands on
  var ICE_BOT = SKY_H + ICE_H;       // waterline
  var HOOK_X = Math.round(W * 0.5);  // hook hangs over the hole
  var HOOK_MIN_Y = ICE_TOP + 10;     // "the ice layer" — collection level
  var HOOK_MAX_Y = H - 22;           // bottom of the water
  var REEL_SPEED = 150;              // px/s upward while holding
  var FALL_SPEED = 95;               // px/s downward by default (slow)
  var FISH_COUNT = 7;
  var CATCH_R = 24;                  // hook-touch-fish radius

  var dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  ctx.scale(dpr, dpr);

  /* ---------- state ---------- */
  var reeling = false;   // the one flag behind the two exclusive states
  var hookY = ICE_TOP + 70;
  var score = 0;
  var carried = null;    // fish object currently on the hook
  var floats = [];       // rising "+1" texts
  var t = 0;             // elapsed seconds, drives wobble/twinkle

  var FISH_TYPES = ["🐟", "🐠", "🐡", "🦐", "🦑", "🐙", "🦀"];

  function rand(a, b) { return a + Math.random() * (b - a); }
  function pick(arr) { return arr[(Math.random() * arr.length) | 0]; }

  function spawnFish(fromLeft) {
    return {
      type: pick(FISH_TYPES),
      x: fromLeft ? rand(-170, -34) : rand(0, W),
      y: rand(ICE_BOT + 26, H - 30),
      speed: rand(24, 74),
      size: rand(23, 30),
      phase: rand(0, Math.PI * 2)
    };
  }

  function refresh(f) { // recycle a fish with fresh traits
    var nf = spawnFish(true);
    f.type = nf.type; f.y = nf.y; f.speed = nf.speed;
    f.size = nf.size; f.phase = nf.phase; f.x = -34;
  }

  var fish = [];
  for (var i = 0; i < FISH_COUNT; i++) fish.push(spawnFish(false));

  var bubbles = [];
  for (var b = 0; b < 14; b++) {
    bubbles.push({ x: rand(10, W - 10), y: rand(ICE_BOT, H), r: rand(1.5, 4), s: rand(12, 34) });
  }

  var stars = [];
  for (var s = 0; s < 7; s++) stars.push({ x: rand(8, W - 8), y: rand(4, SKY_H - 8), r: rand(0.6, 1.6) });

  /* ---------- input: hold = reel up, release = fall ---------- */
  function reelOn(e) {
    if (e.cancelable) e.preventDefault();
    reeling = true;
    try { canvas.setPointerCapture(e.pointerId); } catch (_) { /* older browsers */ }
  }
  function reelOff() { reeling = false; }

  canvas.addEventListener("pointerdown", reelOn);
  canvas.addEventListener("pointerup", reelOff);
  canvas.addEventListener("pointercancel", reelOff);
  window.addEventListener("blur", reelOff);
  canvas.addEventListener("contextmenu", function (e) { e.preventDefault(); });

  /* ---------- update ---------- */
  function update(dt) {
    t += dt;

    // hook: reel up while held, otherwise fall — mutually exclusive via `reeling`
    hookY += (reeling ? -REEL_SPEED : FALL_SPEED) * dt;
    if (hookY < HOOK_MIN_Y) hookY = HOOK_MIN_Y;  // empty hook stops at the ice
    if (hookY > HOOK_MAX_Y) hookY = HOOK_MAX_Y;  // …and rests on the bottom

    // fish swim continuously left -> right, wrapping with new traits
    for (var i = 0; i < fish.length; i++) {
      var f = fish[i];
      f.x += f.speed * dt;
      if (f.x > W + 34) refresh(f);
    }

    // catch: hook touches a fish (one fish at a time)
    if (!carried) {
      for (var j = 0; j < fish.length; j++) {
        var g = fish[j];
        var gy = g.y + Math.sin(t * 1.8 + g.phase) * 4;
        var dx = g.x - HOOK_X, dy = gy - hookY;
        if (dx * dx + dy * dy < CATCH_R * CATCH_R) { carried = g; break; }
      }
    } else if (hookY <= HOOK_MIN_Y + 2) {
      // caught fish reached the ice layer: collected!
      score += 1;
      floats.push({ x: HOOK_X, y: ICE_TOP - 4, life: 1.1 });
      refresh(carried);
      carried = null;
    }

    // bubbles rise
    for (var k = 0; k < bubbles.length; k++) {
      var bb = bubbles[k];
      bb.y -= bb.s * dt;
      bb.x += Math.sin(t * 2 + bb.r * 7) * 6 * dt;
      if (bb.y < ICE_BOT + 6) { bb.y = H - rand(2, 16); bb.x = rand(10, W - 10); }
    }

    // floating "+1" texts
    for (var m = floats.length - 1; m >= 0; m--) {
      floats[m].life -= dt;
      floats[m].y -= 26 * dt;
      if (floats[m].life <= 0) floats.splice(m, 1);
    }
  }

  /* ---------- draw helpers ---------- */
  function emoji(ch, x, y, size, align, baseline) {
    ctx.font = size + 'px "Apple Color Emoji","Segoe UI Emoji","Noto Color Emoji",sans-serif';
    ctx.textAlign = align || "center";
    ctx.textBaseline = baseline || "middle";
    ctx.fillText(ch, x, y);
  }

  /* ---------- draw ---------- */
  function draw() {
    ctx.clearRect(0, 0, W, H);

    /* sky */
    var sky = ctx.createLinearGradient(0, 0, 0, ICE_TOP);
    sky.addColorStop(0, "#0b0b18");
    sky.addColorStop(1, "#151529");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, W, ICE_TOP);

    ctx.fillStyle = "rgba(255,255,255,.75)";
    for (var i = 0; i < stars.length; i++) {
      var st = stars[i];
      ctx.globalAlpha = 0.35 + 0.6 * Math.abs(Math.sin(t * 1.3 + st.x));
      ctx.beginPath(); ctx.arc(st.x, st.y, st.r, 0, 7); ctx.fill();
    }
    ctx.globalAlpha = 1;
    emoji("🌙", W - 26, 16, 17);

    /* water */
    var wat = ctx.createLinearGradient(0, ICE_BOT, 0, H);
    wat.addColorStop(0, "#0e3550");
    wat.addColorStop(1, "#040a14");
    ctx.fillStyle = wat;
    ctx.fillRect(0, ICE_BOT, W, H - ICE_BOT);

    ctx.fillStyle = "rgba(55,230,255,.3)"; // waterline glow
    ctx.fillRect(0, ICE_BOT - 1, W, 2);

    ctx.strokeStyle = "rgba(160,220,255,.22)"; // bubbles
    ctx.lineWidth = 1;
    for (var b2 = 0; b2 < bubbles.length; b2++) {
      var bb = bubbles[b2];
      ctx.beginPath(); ctx.arc(bb.x, bb.y, bb.r, 0, 7); ctx.stroke();
    }

    /* fish (skip the one on the hook — drawn later) */
    for (var j = 0; j < fish.length; j++) {
      var f = fish[j];
      if (f === carried) continue;
      var fy = f.y + Math.sin(t * 1.8 + f.phase) * 4;
      ctx.save();
      ctx.translate(f.x, fy);
      ctx.scale(-1, 1); // emoji fish face left by default; flip to swim right
      emoji(f.type, 0, 0, f.size);
      ctx.restore();
    }

    /* ice */
    var ice = ctx.createLinearGradient(0, ICE_TOP, 0, ICE_BOT);
    ice.addColorStop(0, "#f2f9ff");
    ice.addColorStop(1, "#b9d7ec");
    ctx.fillStyle = ice;
    ctx.fillRect(0, ICE_TOP, W, ICE_H);

    ctx.strokeStyle = "rgba(20,60,90,.18)"; // cracks
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(60, ICE_TOP + 6); ctx.lineTo(96, ICE_TOP + 16); ctx.lineTo(84, ICE_BOT - 4);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(W - 120, ICE_TOP + 4); ctx.lineTo(W - 90, ICE_TOP + 18); ctx.lineTo(W - 104, ICE_BOT - 3);
    ctx.stroke();

    /* hole cut through the ice */
    ctx.fillStyle = "#081522";
    ctx.beginPath();
    ctx.ellipse(HOOK_X, ICE_TOP + 2, 18, 5, 0, 0, 7);
    ctx.fill();
    ctx.fillRect(HOOK_X - 18, ICE_TOP + 2, 36, ICE_H - 2);

    /* fisher + rod */
    var FX = HOOK_X - 84;
    emoji("🧍", FX, ICE_TOP + 1, 32, "center", "bottom");
    ctx.strokeStyle = "#a8814f"; // rod
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(FX + 10, ICE_TOP - 14);
    ctx.lineTo(HOOK_X, 7);
    ctx.stroke();

    /* line + hook */
    ctx.strokeStyle = "rgba(230,240,255,.55)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(HOOK_X, 8);
    ctx.lineTo(HOOK_X, hookY - 12);
    ctx.stroke();
    emoji("🪝", HOOK_X, hookY, 20);

    /* caught fish dangles below the hook, wobbling */
    if (carried) {
      ctx.save();
      ctx.translate(HOOK_X, hookY + 20);
      ctx.rotate(Math.sin(t * 5) * 0.18);
      emoji(carried.type, 0, 0, carried.size * 0.95);
      ctx.restore();
    }

    /* score counter (on the sky strip, acid green like the site) */
    ctx.font = "bold 15px ui-monospace, Menlo, Consolas, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#d7ff3e";
    ctx.fillText("🐟 SCORE " + score, 12, ICE_TOP / 2 + 1);

    /* floating +1 */
    ctx.textAlign = "center";
    for (var m3 = 0; m3 < floats.length; m3++) {
      var fl = floats[m3];
      ctx.globalAlpha = Math.max(0, Math.min(1, fl.life));
      ctx.font = "bold 16px ui-monospace, Menlo, monospace";
      ctx.fillStyle = "#d7ff3e";
      ctx.fillText("+1", fl.x, fl.y);
      ctx.globalAlpha = 1;
    }

    /* hint */
    ctx.font = "11px ui-monospace, Menlo, monospace";
    ctx.textAlign = "center";
    ctx.fillStyle = "rgba(255,255,255,.32)";
    ctx.fillText("HOLD = REEL ↑ · RELEASE = DROP ↓", W / 2, H - 9);
  }

  /* ---------- main loop ---------- */
  var last = performance.now();
  function frame(now) {
    var dt = Math.min((now - last) / 1000, 0.05);
    last = now;
    update(dt);
    draw();
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
})();