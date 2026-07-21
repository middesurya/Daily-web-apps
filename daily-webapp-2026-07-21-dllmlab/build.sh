#!/usr/bin/env bash
# Assemble the self-contained index.html from modular source fragments.
# No bundler, no dependencies — just concatenation.
set -euo pipefail
cd "$(dirname "$0")"
{
  cat _head.html
  echo '<script>'; cat engine.js; echo '</script>'
  echo '<script>'; cat lang.js;   echo '</script>'
  cat _body.html
  echo '<script>'; cat _app.js;   echo '</script>'
  echo '</body></html>'
} > index.html
# validate every inlined <script> block parses
node -e "const fs=require('fs');const h=fs.readFileSync('index.html','utf8');[...h.matchAll(/<script>([\s\S]*?)<\/script>/g)].forEach((b,i)=>{try{new Function(b[1])}catch(e){console.error('SYNTAX ERROR block',i,e.message);process.exit(1)}});console.log('build ok: index.html ('+(fs.statSync('index.html').size/1024|0)+' KB), all script blocks valid')"
