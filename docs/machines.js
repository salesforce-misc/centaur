// Miniature drawings for the three stations in each tool diagram.
(() => {
  const ink = "var(--art-ink)"
  const ivory = "var(--art-face)"
  const sand = "var(--art-shade)"
  const steel = "var(--art-metal)"
  const orange = "var(--art-accent)"
  const slope = 0.57735

  const path = (d, fill = "none", width = 1.6, stroke = ink) =>
    `<path d="${d}" fill="${fill}" stroke="${stroke}" stroke-width="${width}"/>`
  const oval = (x, y, rx, ry, fill, width = 1.6) =>
    `<ellipse cx="${x}" cy="${y}" rx="${rx}" ry="${ry}" fill="${fill}" stroke-width="${width}"/>`
  const dot = (x, y, r = 1, fill = ink) => oval(x, y, r, r, fill, 0)
  const panel = (x, y, w, h, fill, r = 1, width = 1.5) =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke-width="${width}"/>`
  const repeat = (n, draw) => Array.from({ length: n }, (_, i) => draw(i)).join("")

  // The two vertical faces and the horizontal deck share a 30 degree projection.
  const group = (matrix, art) => `<g transform="matrix(${matrix})">${art}</g>`
  const face = (x, y, art) => group(`1 ${slope} 0 1 ${x} ${y}`, art)
  const side = (x, y, art) => group(`1 ${-slope} 0 1 ${x} ${y}`, art)
  const deck = (x, y, art) => group(`1 ${slope} -1 ${slope} ${x} ${y}`, art)

  // x and y mark the upper-left corner of the front face.
  function block(x, y, w, d, h, front, right, top = ivory) {
    return face(x, y, panel(0, 0, w, h, front, 0)) +
      side(x + w, y + w * slope, panel(0, 0, d, h, right, 0)) +
      deck(x + d, y - d * slope, panel(0, 0, w, d, top, 0))
  }

  function drum(x, y, r, depth, h, rim, lid) {
    return path(`M${x-r} ${y}v${h}a${r} ${depth} 0 0 0 ${r*2} 0v${-h}`, rim) +
      oval(x, y, r, depth, lid)
  }

  function plinth(hatch) {
    return path("M31 97 90 130 149 97V102L94 134H86L31 102Z", ink) +
      path("M29 88V98L86 131H94L151 98V88Z", sand) +
      path("M94 121L151 88V98L94 131Z", hatch) +
      path("M29 88 86 55H94L151 88V92L94 125H86L29 92Z", ivory) +
      path("M29 88 86 121H94L151 88M86 125V131M94 125V131", "none", 1) +
      face(36, 99, dot(0, 0) + dot(43, 0) +
        repeat(7, i => panel(6 + i * 3, -1.5, 1.5, 3, ink, 0, 0))) +
      side(99, 125, panel(0, -2.5, 20, 5, ink, 0, 0.8) +
        repeat(3, i => path(`M${i*6} 2.5l3-5h3l-3 5Z`, orange, 0)) + dot(44, 0)) +
      dot(36, 88) + dot(144, 88) + dot(90, 117) +
      path("M45 90 90 65 135 91 90 114Z", sand, 0)
  }

  const keyboard = (x, y, w) => deck(x, y,
    repeat(3, row => repeat(9, col =>
      panel(col * (w / 9), row * 3.6, w / 9 - 1.1, 2.5, row === 0 && col === 8 ? orange : ink, 0.4, 0))))

  function terminal(hatch) {
    return block(58, 67, 45, 27, 10, sand, hatch) +
      face(58, 67, panel(7, 4, 22, 1.7, ink, 0, 0) + dot(38, 5, 2, orange)) +
      block(54, 29, 49, 30, 40, ivory, hatch) +
      deck(84, 12, repeat(6, i => path(`M12 ${5+i*2.7}h21`, "none", 1.2))) +
      side(103, 57, repeat(6, i => path(`M${8+i*3} 6v12`, "none", 1.7)) +
        panel(9, 29, 14, 5, sand, 1, 1)) +
      face(54, 29,
        panel(4, 4, 40, 30, steel, 4) + panel(7, 6, 35, 25, ink, 3) +
        path("M13 12l6 5-6 5M23 23h9", "none", 3, orange) +
        dot(41, 37) + dot(37, 37)) +
      block(44, 80, 44, 11, 3, sand, ink) + keyboard(55, 75.5, 41)
  }

  function code(hatch) {
    return block(46, 79, 54, 34, 4, sand, hatch) +
      keyboard(74, 66, 44) + deck(70, 78, panel(0, 0, 16, 9, sand, 1, 1)) +
      block(77, 20, 54, 4, 41, ink, hatch) +
      face(77, 20,
        panel(3, 3, 48, 35, ivory, 1) + path("M3 9h48", "none", 1) +
        dot(7, 6, 1.3, orange) + dot(11, 6) + dot(15, 6) +
        path("M18 17l-7 6 7 6M36 17l7 6-7 6", "none", 3) +
        path("M31 14l-8 18", "none", 4, orange))
  }

  function document(hatch) {
    return block(62, 20, 46, 9, 63, sand, hatch) +
      side(108, 20 + 46 * slope, path("M3 0v63M6 0v63", "none", 0.8)) +
      face(62, 20,
        panel(2, 2, 42, 58, ivory, 0, 1.1) +
        path("M11-2H18C18-13 28-13 28-2H35V7H11Z", orange) +
        dot(23, -4, 2) + path("M14 4H32M6 12H40", "none", 1.2) +
        repeat(4, i => path(`M6 ${19+i*5}h${i === 3 ? 21 : 32}`, "none", 1.6)) +
        panel(6, 42, 10, 10, sand, 0.5, 1.2) + path("M21 43h17M21 48h13M21 53h15", "none", 1.3) +
        path("M9 46l3 4 7-12", "none", 2.8, orange))
  }

  function repo(hatch) {
    return face(78, 16, path("M0 0H19L24 5H49V57H0Z", orange)) +
      path("M56 86 105 114 127 101 78 73Z", hatch) +
      repeat(3, i => face(74 - i*6, 24 + i*5,
        path("M0 0H47V48H0Z", i === 1 ? sand : ivory) +
        path("M5 6H34M5 12H41M5 17H25", "none", 1.25))) +
      path("M105 114L127 101V83L119 86L115 94L111 91L107 98L102 96Z", hatch) +
      face(56, 86, path("M0 0H49L42-29H20L15-24H-7Z", orange) +
        panel(2, -19, 18, 8, ivory, 1, 1) + path("M5-15h12M3-4h41", "none", 1))
  }

  function database(hatch) {
    return repeat(3, i => {
      const y = 71 - i * 21
      return drum(90, y + 5, 30, 15, 14, ink, steel) +
        drum(90, y, 33, 16.5, 15, ivory, sand) +
        path(`M108 ${y + 14}q14-5 15-14v15q-1 9-15 14Z`, hatch, 0.8) +
        panel(78, y + 20, 14, 6, orange, 2, 1.3) +
        dot(98, y + 23, 1.5) + dot(103, y + 22, 1.5)
    }) + oval(90, 29, 25, 12, ivory, 1) +
      oval(90, 29, 10, 5, ink, 1) + oval(90, 29, 5, 2.5, orange, 1)
  }

  function lock(hatch) {
    const shackle = "M78 59V32C78 3 111 19 111 45V72"
    return path(shackle, "none", 14) + path(shackle, "none", 10, steel) +
      path("M75 56V32C75 6 105 21 108 45V70", "none", 3, ivory) +
      block(58, 50, 47, 20, 34, orange, hatch, "#ff9866") +
      face(58, 50, dot(5, 5) + dot(42, 5) + dot(5, 29) + dot(42, 29) +
        dot(24, 13, 6) + path("M22 16L19 27H29L26 16Z", ink, 0))
  }

  function trash(hatch) {
    return path("M62 47L68 93Q90 113 112 93L118 47Z", ivory) +
      path("M101 57L118 47L112 93L100 99Z", hatch, 1) +
      repeat(6, i => {
        const x = i * 8 - 20
        return path(`M${90+x} ${64-x*x/80}l${-x*0.16} 27`, "none", 2.1)
      }) +
      drum(90, 42, 30, 15, 9, orange, ivory) +
      oval(90, 42, 22, 10, sand, 1) +
      path("M79 40V31L87 27L101 35V44L97 46V37L84 30V42Z", ink) +
      path("M79 31L87 27L101 35L94 39Z", ivory)
  }

  function check(hatch) {
    return block(67, 77, 32, 15, 9, sand, hatch) +
      group("1 .31 0 1 90 59",
        oval(7, -6, 34, 35, hatch) + oval(0, 0, 34, 35, ivory, 2) +
        oval(0, 0, 29, 30, orange) +
        path("M-19 0L-12-6L-4 3L14-17L21-11L-4 17Z", ivory, 2))
  }

  function search(hatch) {
    return block(61, 80, 24, 17, 8, sand, hatch) +
      path("M97 68L124 95", "none", 11) +
      path("M97 68L124 95", "none", 8, steel) +
      path("M104 76L111 69L131 89Q133 97 121 100L101 81Z", orange) +
      path("M101 81L111 69M105 85L115 73M118 97L128 86", "none", 1.2) +
      group("1 .23 0 1 78 51",
        oval(6, -5, 31, 33, hatch) + oval(0, 0, 31, 33, ivory, 2) +
        oval(0, 0, 26, 28, steel) + oval(2, -1, 24, 26, ivory, 1.2) +
        path("M-15 0H15M0-15V15", "none", 1) + oval(0, 0, 9, 10, orange) +
        path("M-16-8L-8-17M-12-6L-6-13", "none", 2, steel))
  }

  function branch(hatch) {
    const tubes = "M71 30V83M71 74C71 50 109 88 109 49"
    const fork = path(tubes, "none", 11) + path(tubes, "none", 7, sand) +
      repeat(3, i => {
        const x = [71, 109, 71][i]
        const y = [30, 49, 83][i]
        return oval(x+4, y-3, 11, 12, hatch) +
          oval(x, y, 11, 12, i === 1 ? orange : ivory, 2) + dot(x, y, 4)
      })
    return block(58, 76, 29, 24, 10, sand, hatch) + fork
  }

  function graph(hatch) {
    return repeat(3, i => block(91 - 19*i, 30 + 24*i, 22, 14, 45 - 13*i,
      i === 0 ? orange : ivory, hatch)) +
      path("M50 67 68 41 80 40 99 12", "none", 3) +
      repeat(4, i => oval([50, 68, 80, 99][i], [67, 41, 40, 12][i], 4, 4, i === 3 ? orange : ivory))
  }

  function model(hatch) {
    const pins = repeat(7, i => {
      const x = 53 + 5*i
      const y = 73 + 5*i*slope
      return path(`M${x} ${y}v10l-5 3h3l5-3v-10Z`, ivory, 1)
    })
    return block(50, 62, 40, 40, 21, ink, hatch, sand) +
      pins + group("-1 0 0 1 180 0", pins) +
      block(62, 50, 28, 28, 12, orange, hatch, orange) +
      deck(90, 34, path("M14 2Q14 14 26 14Q14 14 14 26Q14 14 2 14Q14 14 14 2Z", ivory))
  }

  function rocket(hatch) {
    return drum(90, 88, 24, 11, 7, hatch, sand) +
      drum(90, 79, 13, 6, 10, ink, steel) +
      path("M74 56Q53 65 56 92L78 78M106 56Q127 65 124 92L102 78", orange, 2) +
      path("M90 8Q61 39 75 79Q90 90 105 79Q119 39 90 8Z", ivory, 2) +
      path("M103 31Q111 49 105 79L97 83Q105 54 99 31Z", hatch, 0.8) +
      path("M90 8Q82 16 77 29Q90 36 103 29Q98 16 90 8Z", orange, 2) +
      oval(86, 48, 10, 11, sand) + oval(86, 48, 7, 8, ink) +
      path("M83 48Q83 44 86 44", "none", 2, ivory) +
      path("M86 63L91 74V99L85 96L81 79Z", orange, 1.8)
  }

  const drawings = {
    terminal, code, document, repo, database, lock, trash, check, search, branch, graph, model, rocket
  }

  window.centaurMachine = function (icon, id) {
    const hatch = `url(#grain-${id})`
    return `<svg viewBox="0 0 180 140" aria-hidden="true" xmlns="http://www.w3.org/2000/svg"
      fill="none" stroke="${ink}" stroke-linejoin="round" stroke-linecap="round">
      <defs>
        <pattern id="grain-${id}" width="3.5" height="3.5" patternUnits="userSpaceOnUse">
          <rect width="3.5" height="3.5" fill="${sand}" stroke="none"/>
          <path d="M0 3.5L3.5 0 M-1 1L1-1 M2.5 4.5L4.5 2.5" stroke-width=".7"/>
        </pattern>
      </defs>
      ${plinth(hatch)}${drawings[icon](hatch)}
    </svg>`
  }
})()
