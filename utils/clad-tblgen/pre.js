// clad-tblgen runs under node during the build and is given its inputs and
// outputs by their host paths. Mount each top-level directory of the host at
// its own path, so that those paths mean the same thing here. /dev and /proc
// stay Emscripten's own.
//
// -sNODERAWFS would do this, but with emsdk 6.0.8, which CI uses, it fails on
// fstat of the standard streams. It works from 7.0.5 (see CppInterOp
// 20de9bbae), and this file can go once CI moves past it.
var Module = {
  preRun: [function () {
    const fs = require('fs');
    for (const name of fs.readdirSync('/')) {
      const dir = '/' + name;
      if (dir === '/dev' || dir === '/proc')
        continue;
      // Only real directories: NODEFS cannot mount a link such as /lib on a
      // merged /usr, and the paths the build uses do not go through one.
      if (!fs.lstatSync(dir).isDirectory())
        continue;
      FS.mkdirTree(dir);
      FS.mount(NODEFS, { root: dir }, dir);
    }
  }]
};
