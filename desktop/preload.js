const { contextBridge, ipcRenderer } = require('electron')

// The only native capability the interface gets: picking a study-pack file.
contextBridge.exposeInMainWorld('canopy', {
  choosePack: () => ipcRenderer.invoke('choose-pack'),
  version: process.env.npm_package_version,
})
