pub fn kvm_html_page() -> &'static str {
    r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>CranOS Bare-Metal KVM</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:#090d14;color:#e2e8f0;font:13px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;height:100vh;display:flex;flex-direction:column;overflow:hidden}
  #bar{display:flex;align-items:center;gap:8px;padding:8px 12px;background:#111827;border-bottom:1px solid #1f2937;flex-wrap:wrap}
  .pill{background:#1e293b;border:1px solid #334155;border-radius:6px;padding:3px 8px;color:#38bdf8}
  button{background:#1e293b;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:4px 10px;cursor:pointer;font:inherit}
  button:hover{background:#334155}
  button.warn{border-color:#ef4444;color:#fca5a5}
  #stage{flex:1;display:flex;align-items:center;justify-content:center;overflow:hidden;position:relative;background:#020617}
  #fb{max-width:100%;max-height:100%;object-fit:contain;cursor:crosshair;user-select:none;outline:none}
  #logs{display:none;height:210px;background:#020617;border-top:1px solid #1f2937;padding:8px 12px;overflow:auto;white-space:pre-wrap;color:#94a3b8;font-size:12px}
</style>
</head>
<body>
<div id="bar">
  <strong>CranOS KVM</strong>
  <span id="stat" class="pill">connecting...</span>
  <button onclick="toggleScale()">Scale: <span id="sc">2x</span></button>
  <button onclick="sendKey('F2')">F2 Bench</button>
  <button onclick="sendKey('F5')">F5 Power</button>
  <button onclick="sendKey('F7')">F7 Models</button>
  <button onclick="sendKey('F8')">F8 Ring-0</button>
  <button onclick="sendKey('Escape')">Esc</button>
  <button onclick="showDrawer('triage')">Triage</button>
  <button onclick="showDrawer('boot')">Boot Entries</button>
  <button onclick="downloadFile('/capture.pcap?ms=2000','cranos.pcap')">PCAP 2s</button>
  <button onclick="downloadFile('/bundle.json','cranos-bundle.json')">Bundle</button>
  <button onclick="showDrawer('logs')">Serial Logs</button>
  <button class="warn" onclick="if(confirm('Reboot back to default OS?')) post({type:'reboot'})">Reboot</button>
</div>
<div id="stage">
  <img id="fb" tabindex="0" draggable="false" alt="CranOS Framebuffer">
</div>
<pre id="logs"></pre>
<script>
let scale = 2, natW = 1920, natH = 1080, drawerMode = '', lastMove = 0;
const img = document.getElementById('fb');
const stat = document.getElementById('stat');
const logsEl = document.getElementById('logs');
const authTok = new URLSearchParams(location.search).get('token') || '';
function withTok(url) {
  if (!authTok) return url;
  return url + (url.includes('?') ? '&' : '?') + 'token=' + encodeURIComponent(authTok);
}
function authHeaders(extra) {
  const h = Object.assign({}, extra || {});
  if (authTok) h['Authorization'] = 'Bearer ' + authTok;
  return h;
}
function post(obj) {
  fetch('/input', {method:'POST', headers:authHeaders({'Content-Type':'application/json'}), body:JSON.stringify(obj)}).catch(()=>{});
}
function sendKey(code) { post({type:'key', code}); img.focus(); }
function toggleScale() {
  scale = (scale === 2) ? 1 : 2;
  document.getElementById('sc').textContent = (scale === 1) ? '1x Native' : '2x Fast';
}
function downloadFile(path, name) {
  const a = document.createElement('a');
  a.href = withTok(path);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
}
function showDrawer(mode) {
  if (drawerMode === mode) {
    drawerMode = '';
    logsEl.style.display = 'none';
    return;
  }
  drawerMode = mode;
  logsEl.style.display = 'block';
  logsEl.textContent = 'loading ' + mode + '...';
  if (mode === 'logs') refreshLogs();
  else if (mode === 'triage') {
    fetch('/triage', {headers:authHeaders()}).then(r => r.text()).then(t => { logsEl.textContent = t; }).catch(()=>{});
  } else if (mode === 'boot') {
    fetch('/boot/entries', {headers:authHeaders()}).then(r => r.text()).then(t => { logsEl.textContent = t; }).catch(()=>{});
  }
}
function coords(e) {
  const r = img.getBoundingClientRect();
  const x = Math.round(((e.clientX - r.left) / r.width) * (natW - 1));
  const y = Math.round(((e.clientY - r.top) / r.height) * (natH - 1));
  return {x: Math.max(0, Math.min(natW - 1, x)), y: Math.max(0, Math.min(natH - 1, y))};
}
img.addEventListener('mousedown', e => {
  e.preventDefault(); img.focus();
  const c = coords(e);
  post({type:'mouse', x:c.x, y:c.y, action:'down', button:e.button === 2 ? 1 : (e.button === 1 ? 2 : 0)});
});
img.addEventListener('mouseup', e => {
  e.preventDefault();
  const c = coords(e);
  post({type:'mouse', x:c.x, y:c.y, action:'up', button:e.button === 2 ? 1 : (e.button === 1 ? 2 : 0)});
});
img.addEventListener('mousemove', e => {
  const now = performance.now();
  if (now - lastMove < 35) return;
  lastMove = now;
  const c = coords(e);
  post({type:'mouse', x:c.x, y:c.y, action:'move'});
});
img.addEventListener('contextmenu', e => e.preventDefault());
img.addEventListener('wheel', e => {
  e.preventDefault();
  const c = coords(e);
  post({type:'mouse', x:c.x, y:c.y, action:'wheel', delta: e.deltaY < 0 ? 1 : -1});
}, {passive:false});
window.addEventListener('keydown', e => {
  if (e.metaKey) return;
  e.preventDefault();
  // The page sends each event as a press and a release. A repeat of the restart keys would count as a new press.
  if (e.repeat && e.key === 'Delete' && e.ctrlKey && e.altKey) return;
  const code = e.key.length === 1 ? e.key : e.key;
  post({type:'key', code, ctrl:e.ctrlKey, alt:e.altKey, shift:e.shiftKey});
});

function nextFrame() {
  const loader = new Image();
  const curScale = scale;
  loader.onload = () => {
    img.src = loader.src;
    natW = loader.naturalWidth * curScale;
    natH = loader.naturalHeight * curScale;
    setTimeout(nextFrame, 90);
  };
  loader.onerror = () => setTimeout(nextFrame, 500);
  loader.src = withTok('/screen.bmp?scale=' + curScale + '&t=' + Date.now());
}
function refreshHealth() {
  fetch('/health').then(r => r.json()).then(d => {
    stat.textContent = `${d.ip} | CPU ${d.cpu_c}C ${d.cpu_mhz}MHz | GPU ${d.gpu_c}C | ${d.model || 'Model Chooser'} | ${d.vnc_port ? "VNC :" + d.vnc_port : "VNC off"}`;
  }).catch(() => { stat.textContent = 'reconnecting...'; });
}
function refreshLogs() {
  if (drawerMode !== 'logs') return;
  fetch('/logs', {headers:authHeaders()}).then(r => r.text()).then(t => {
    logsEl.textContent = t;
    logsEl.scrollTop = logsEl.scrollHeight;
  }).catch(()=>{});
}
nextFrame();
refreshHealth();
setInterval(refreshHealth, 1500);
setInterval(refreshLogs, 2000);
img.focus();
</script>
</body>
</html>
"#
}
