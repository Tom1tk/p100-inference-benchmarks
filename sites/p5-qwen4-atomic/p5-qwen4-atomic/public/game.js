/* ============================================================
   Ice Fishing — p5-qwen4-atomic mini-game
   Self-contained: hooks <canvas id="iceGame"> and runs itself.
   Hold mouse/touch to reel the hook up; release to let it sink.
   Touch a fish to catch it, reel it into the ice to score.
   ============================================================ */
(function () {
  const canvas = document.getElementById('iceGame');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');

  const W = canvas.width;          // 640
  const H = canvas.height;         // 420
  const ICE_H = 46;                // ice layer thickness
  const HOOK_X = W / 2;            // hook hangs from the rod, fixed x

  const FALL_SPEED = 62;           // px/s downward
  const REEL_SPEED = 150;          // px/s upward
  const HOOK_MIN = ICE_H + 16;     // stops at the ice when fully reeled
  const HOOK_MAX = H - 26;
  const CATCH_RADIUS = 22;

  const FISH_KINDS = ['🐟', '🐠', '🐡', '🦐', '🐟', '🐟'];

  /* ---------- state ---------- */
  const hook = { y: ICE_H + 30 };
  let reeling = false;             // mutually exclusive: reeling XOR falling
  let score = 0;
  let attached = null;             // caught fish following the hook

  function randomDepth() {
    return ICE_H + 50 + Math.random() * (H - ICE_H - 90);
  }

  const fishes = Array.from({ length: 6 }, () => ({
    emoji: FISH_KINDS[Math.floor(Math.random() * FISH_KINDS.length)],
    x: Math.random() * W,
    y: randomDepth(),
    speed: 40 + Math.random() * 75, // varying speeds, left → right
    size: 20 + Math.random() * 8,
    caught: false,
  }));

  function respawn(fish) {
    fish.emoji = FISH_KINDS[Math.floor(Math.random() * FISH_KINDS.length)];
    fish.x = -30;
    fish.y = randomDepth();
    fish.speed = 40 + Math.random() * 75;
    fish.caught = false;
  }

  /* ---------- input: hold to reel ---------- */
  function press(e) { reeling = true; if (e.cancelable) e.preventDefault(); }
  function release() { reeling = false; }

  canvas.addEventListener('mousedown', press);
  window.addEventListener('mouseup', release);
  canvas.addEventListener('touchstart', press, { passive: false });
  window.addEventListener('touchend', release);
  window.addEventListener('touchcancel', release);
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());

  /* ---------- update ---------- */
  function update(dt) {
    // hook: reel up or fall down — never both
    if (reeling) hook.y -= REEL_SPEED * dt;
    else hook.y += FALL_SPEED * dt;
    hook.y = Math.max(HOOK_MIN, Math.min(HOOK_MAX, hook.y));

    // fish swim continuously left → right
    for (const fish of fishes) {
      if (fish.caught) continue;
      fish.x += fish.speed * dt;
      if (fish.x > W + 34) respawn(fish);

      // collision: hook touches a free fish → caught
      if (!attached) {
        const dx = fish.x - HOOK_X;
        const dy = fish.y - hook.y;
        if (dx * dx + dy * dy < CATCH_RADIUS * CATCH_RADIUS) {
          fish.caught = true;
          attached = fish;
        }
      }
    }

    // caught fish that reaches the ice layer is collected
    if (attached) {
      const fishY = hook.y + 14;
      if (fishY - 10 <= ICE_H) {
        score++;
        respawn(attached);
        attached = null;
      }
    }
  }

  /* ---------- draw ---------- */
  function draw() {
    // water
    const water = ctx.createLinearGradient(0, ICE_H, 0, H);
    water.addColorStop(0, '#1e3a5f');
    water.addColorStop(1, '#0b1526');
    ctx.fillStyle = water;
    ctx.fillRect(0, ICE_H, W, H - ICE_H);

    // ice layer
    const ice = ctx.createLinearGradient(0, 0, 0, ICE_H);
    ice.addColorStop(0, '#e8f4ff');
    ice.addColorStop(1, '#b9d9f2');
    ctx.fillStyle = ice;
    ctx.fillRect(0, 0, W, ICE_H);

    // fishing hole
    ctx.fillStyle = '#1e3a5f';
    ctx.beginPath();
    ctx.ellipse(HOOK_X, ICE_H, 34, 10, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#8fc0e8';
    ctx.lineWidth = 2;
    ctx.stroke();

    // fisher on the ice, rod over the hole
    ctx.font = '34px serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText('🧍', HOOK_X - 52, ICE_H - 6);
    ctx.font = '30px serif';
    ctx.fillText('🎣', HOOK_X + 4, ICE_H - 14);

    // line from rod tip down to hook
    const rodTipX = HOOK_X + 22, rodTipY = ICE_H - 26;
    ctx.strokeStyle = 'rgba(230,240,255,.75)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(rodTipX, rodTipY);
    ctx.lineTo(HOOK_X, hook.y);
    ctx.stroke();

    // fish
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const fish of fishes) {
      if (fish.caught) continue;
      ctx.font = fish.size + 'px serif';
      ctx.fillText(fish.emoji, fish.x, fish.y);
    }

    // caught fish follows the hook
    if (attached) {
      ctx.font = attached.size + 'px serif';
      ctx.fillText(attached.emoji, HOOK_X, hook.y + 14);
    }

    // hook
    ctx.font = '18px serif';
    ctx.fillText('🪝', HOOK_X, hook.y);

    // score counter
    ctx.textAlign = 'right';
    ctx.font = '700 20px monospace';
    ctx.fillStyle = '#123';
    ctx.fillText('🏆 ' + score, W - 18, ICE_H / 2 + 1);

    // hint while idle
    ctx.textAlign = 'left';
    ctx.font = '12px monospace';
    ctx.fillStyle = 'rgba(18,40,60,.55)';
    ctx.fillText('hold to reel · release to sink', 14, ICE_H / 2 + 1);
  }

  /* ---------- loop ---------- */
  let last = performance.now();
  function frame(now) {
    const dt = Math.min((now - last) / 1000, 0.05);
    last = now;
    update(dt);
    draw();
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
})();