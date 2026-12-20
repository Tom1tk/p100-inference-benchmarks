const express = require('express');
const path = require('path');

const app = express();
const PORT = process.env.PORT || 4006;
const PUBLIC_DIR = path.join(__dirname, 'public');

app.use(express.static(PUBLIC_DIR));

app.get('/', (req, res) => {
  res.sendFile(path.join(PUBLIC_DIR, 'index.html'));
});

app.listen(PORT, '0.0.0.0', () => {
  console.log(`p5-nemotron-stock is running at http://localhost:${PORT}`);
});
