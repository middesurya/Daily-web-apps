#!/usr/bin/env python3
"""Rebuild index.html from shell.html + the Node-tested engine + app.js."""
import re, subprocess, sys, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
core = (root/'src'/'core.js').read_text().split('module.exports = {')[0]
core += "\nfunction setTape(t){ TAPE = t; }\nfunction getTape(){ return TAPE; }\n"
model = (root/'src'/'model.js').read_text()
model = model.replace("const C = require('./core.js');", "")
model = re.sub(r"const \{ T, param,.*?\} = C;\n", "", model, flags=re.S)
model = model.replace("C.getTape()", "getTape()").replace("C.add", "add").replace("C.setTape", "setTape")
model = model.split("module.exports = {")[0]
engine = core + "\n" + model
app = (root/'app.js').read_text()
combined = engine + "\n" + app
(root/'src'/'_combined.js').write_text(combined)
r = subprocess.run(['node','-e',f'new Function(require("fs").readFileSync("{root}/src/_combined.js","utf8"))'],capture_output=True,text=True)
if r.returncode: print(r.stderr); sys.exit(1)
html = (root/'shell.html').read_text().replace('/*__ENGINE__*/', engine).replace('/*__APP__*/', app)
(root/'index.html').write_text(html)
(root/'src'/'_combined.js').unlink()
print("built index.html", len(html), "bytes")
