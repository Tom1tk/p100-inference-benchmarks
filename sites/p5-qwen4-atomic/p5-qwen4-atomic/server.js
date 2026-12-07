const path = require('path');
const express = require('express');

const app = express();
const PORT = process.env.PORT || 4004;

app.use(express.static(path.join(__dirname, 'public')));

app.get('/health', (req, res) => {
  res.json({ status: 'ok', service: 'p5-qwen4-atomic', uptime: process.uptime() });
});

app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

app.listen(PORT, () => {
  console.log(`p5-qwen4-atomic site listening on http://localhost:${PORT}`);
});