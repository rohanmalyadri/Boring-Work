// Canopy desktop shell: starts the bundled local server, then shows the interface it serves.
// Nothing listens beyond 127.0.0.1, and the study lives in the user's own app-data folder.
const { app, BrowserWindow, dialog, ipcMain, shell } = require('electron')
const { spawn } = require('node:child_process')
const fs = require('node:fs')
const path = require('node:path')
const http = require('node:http')

let server = null
let win = null

function serverCommand() {
  const exe = process.platform === 'win32' ? 'canopy-server.exe' : 'canopy-server'
  const packaged = path.join(process.resourcesPath || '', 'server', exe)
  if (app.isPackaged && fs.existsSync(packaged)) return { cmd: packaged, args: ['--port', '0'], cwd: path.dirname(packaged) }
  // development: run the repository's Python environment
  const repo = path.resolve(__dirname, '..')
  const py = process.platform === 'win32' ? path.join(repo, '.venv', 'Scripts', 'python.exe') : path.join(repo, '.venv', 'bin', 'python')
  return { cmd: fs.existsSync(py) ? py : 'python3', args: ['-m', 'canopy.server', '--port', '0'], cwd: path.join(repo, 'backend') }
}

function startServer() {
  return new Promise((resolve, reject) => {
    const home = process.env.CANOPY_HOME || path.join(app.getPath('userData'), 'study')
    fs.mkdirSync(home, { recursive: true })
    const { cmd, args, cwd } = serverCommand()
    const env = { ...process.env, CANOPY_HOME: home, CANOPY_SETTINGS: path.join(app.getPath('userData'), 'settings.json'), PYTHONUNBUFFERED: '1' }
    server = spawn(cmd, args, { cwd, env, windowsHide: true })
    let out = ''
    const timer = setTimeout(() => reject(new Error('The local server did not start within 90 s.\n' + out.slice(-800))), 90000)
    server.stdout.on('data', (d) => {
      out += d.toString()
      const m = out.match(/CANOPY_PORT (\d+)/)
      if (m) { clearTimeout(timer); resolve(Number(m[1])) }
    })
    server.stderr.on('data', (d) => { out += d.toString() })
    server.on('exit', (code) => { clearTimeout(timer); if (code) reject(new Error(`The local server stopped (code ${code}).\n` + out.slice(-800))) })
  })
}

function waitHealthy(port, tries = 120) {
  return new Promise((resolve, reject) => {
    const once = (n) => http.get({ host: '127.0.0.1', port, path: '/api/health', timeout: 1500 }, (r) => {
      r.resume()
      r.statusCode === 200 ? resolve() : n > 0 ? setTimeout(() => once(n - 1), 500) : reject(new Error('Server not healthy'))
    }).on('error', () => (n > 0 ? setTimeout(() => once(n - 1), 500) : reject(new Error('Server not reachable'))))
    once(tries)
  })
}

async function createWindow() {
  win = new BrowserWindow({
    width: 1440, height: 900, minWidth: 390, minHeight: 600, backgroundColor: '#0B100F', title: 'Canopy', show: true,
    webPreferences: { preload: path.join(__dirname, 'preload.js'), contextIsolation: true, nodeIntegration: false, sandbox: true },
  })
  win.setMenuBarVisibility(false)
  await win.loadFile(path.join(__dirname, 'loading.html'))
  // links to sources (iNaturalist, licences) open in the user's browser, never inside the app
  win.webContents.setWindowOpenHandler(({ url }) => { if (/^https?:/.test(url)) shell.openExternal(url); return { action: 'deny' } })
  win.webContents.on('will-navigate', (e, url) => { if (!url.startsWith('http://127.0.0.1:')) { e.preventDefault(); if (/^https?:/.test(url)) shell.openExternal(url) } })
  try {
    const port = await startServer()
    await waitHealthy(port)
    await win.loadURL(`http://127.0.0.1:${port}/`)
  } catch (e) {
    const msg = String(e.message || e).replace(/`/g, "'")
    win.webContents.executeJavaScript(`document.getElementById('msg').textContent='Canopy could not start.';document.getElementById('err').textContent=${JSON.stringify(msg)}`)
  }
}

ipcMain.handle('choose-pack', async () => {
  const r = await dialog.showOpenDialog(win, { title: 'Choose a Canopy study pack', properties: ['openFile'], filters: [{ name: 'Canopy study pack', extensions: ['zip'] }] })
  return r.canceled ? null : r.filePaths[0]
})

if (!app.requestSingleInstanceLock()) app.quit()
else {
  app.on('second-instance', () => { if (win) { if (win.isMinimized()) win.restore(); win.focus() } })
  app.whenReady().then(createWindow)
  app.on('window-all-closed', () => app.quit())
  app.on('before-quit', () => { if (server && !server.killed) server.kill() })
}
