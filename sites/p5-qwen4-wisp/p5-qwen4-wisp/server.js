const express = require('express');
const path = require('path');

const app = express();
const PORT = 4003;

app.use(express.static(path.join(__dirname, 'public')));

app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

app.listen(PORT, () => {
  console.log(`p5-qwen4-wisp site running at http://localhost:${PORT}`);
});