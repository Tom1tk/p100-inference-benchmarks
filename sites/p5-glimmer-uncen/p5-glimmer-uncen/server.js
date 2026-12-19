const express = require('express');
const path = require('path');

const app = express();
const PORT = 4005;

app.use(express.static(path.join(__dirname, 'public')));

app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

app.get('/health', (req, res) => {
  res.json({ status: 'ok', service: 'p5-glimmer-uncen', port: PORT });
});

app.listen(PORT, () => {
  console.log(`p5-glimmer-uncen site running at http://localhost:${PORT}`);
});
