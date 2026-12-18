// Figures use the same drafting scale, plate edges and symbols as the tool diagrams.
(() => {
  const ink = "var(--art-ink)", paper = "var(--art-face)"
  const shade = "var(--art-shade)", orange = "var(--art-accent)"
  const path = (d, fill = "none", width = 1.6, stroke = ink) =>
    `<path d="${d}" stroke="${stroke}" fill="${fill}" stroke-width="${width}"/>`
  const repeat = (n, draw) => Array.from({length: n}, (_, i) => draw(i)).join("")
  const dashed = d => `<path d="${d}" stroke-dasharray="5 6"/>`
  const dot = (x,y,r=3,fill=ink) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${ink}" stroke-width="1.2"/>`
  const group = (transform, inside) => `<g transform="${transform}">${inside}</g>`
  const move = (x, y, inside) => group(`translate(${x} ${y})`, inside)
  const caption = (x, y, text, small=false, anchor="middle") =>
    `<text x="${x}" y="${y}" text-anchor="${anchor}" stroke="none" class="${small ? "annotation" : "caption"}">${text}</text>`
  const number = (x, y, n) => dot(x, y, 17, ink) +
    `<text x="${x}" y="${y + 5}" text-anchor="middle" class="badge" stroke="none">0${n}</text>`

  function figure(id, height, art) {
    document.getElementById(id).innerHTML = `<svg viewBox="0 0 580 ${height}" aria-hidden="true"
      fill="none" stroke="${ink}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
      <defs>
        <pattern id="hatch-${id}" patternUnits="userSpaceOnUse" width="5" height="5">
          <rect width="5" height="5" stroke="none" fill="${shade}"/>
          <path d="M-1 1L1-1M0 5L5 0M4 6L6 4" stroke-width=".85"/>
        </pattern>
      </defs>${art}</svg>`
  }

  // Each miniature sits on a plinth with its centre at (90, 94) in machine coordinates.
  function machine(icon, id, x, y, scale=1) {
    return window.centaurMachine(icon, "fig-" + id).replace("<svg ",
      `<svg x="${x-90*scale}" y="${y-94*scale}" width="${180*scale}" height="${140*scale}" `)
  }

  function plate(id, x, y, w, h, height, bright=false) {
    const outline = `M${-w} 0 L-8 ${-h} H8 L${w} 0 8 ${h}H-8Z`
    const vent = repeat(6, k => path(`M${24+k*6} -1v6`,"none",2))
    return move(x, y,
      move(0, height+5, path(outline, ink)) +
      path(`M${-w} 0v${height}L-8 ${h+height}H8L${w} ${height}V0Z`, bright ? "#fa5022" : shade) +
      path(`M${w} 0V${height}L8 ${h+height}V${h}Z`, `url(#hatch-${id})`) +
      path(`M-8 ${h}v${height}`) +
      path(outline, bright ? "#ff7946" : paper, 2.2) +
      group("scale(.94 .93)", path(outline, "none", 1)) +
      group(`matrix(1 ${h/(w-8)} 0 1 ${-w} ${height/2-2})`,
        dot(10,2,1.7) + vent + dot(w-19, 2, 1.7) +
        repeat(3,k => dot(w-62+8*k,2,2.3, k === 0 ? orange : paper))) +
      dot(-w+17,0,2.3,shade) + dot(w-17,0,2.3,shade) +
      dot(0,-h+10,2.3,shade) + dot(0,h-10,2.3,shade))
  }

  function cable(d, live=true) {
    return path(d, "none", 8) + path(d, "none", 4.6, live ? orange : paper)
  }

  const layerNote = (n,y,title,note) =>
    path(`M377 ${y}h33`) + dot(377,y,3,orange) + number(424,y,n) +
    caption(450, y+5, title, false, "start") +
    caption(450, y+26, note, true, "start")

  // Exploded view. The eleven contact pads represent the eleven typed tool calls.
  const bus = group("matrix(1 .49 -1 .49 213 213)",
    path("M0 0H114V114H0Z", paper, 2) +
    repeat(11, i => path(`M${7+i*9.4} 9v12h5V9zM${7+i*9.4} 93v12h5V93z`, ink, 1)) +
    path("M15 30h84v54H15z", ink) +
    `<text x="57" y="68" font-size="32" font-weight="700" stroke="none" fill="${paper}" text-anchor="middle">MCP</text>`)

  figure("layers", 549,
    plate("layers",213,428,172,83,21) +
    cable("M121 418l92 48 89-48") +
    machine("model","agent",128,418,.86) +
    machine("database","state",298,418,.86) +
    machine("branch","git",213,462,.8) +
    dashed("M51 420V274M375 420V274") +
    plate("layers",213,269,172,83,17,true) + bus +
    dashed("M51 262V125M375 262V125") +
    plate("layers",213,130,172,83,19) +
    machine("terminal","client",141,128,1.12) +
    machine("code","script",285,128,1.12) +
    layerNote(1,139,"Caller","Chat or code") +
    layerNote(2,277,"MCP","Tool calls") +
    layerNote(3,439,"Centaur","Local work"))

  function globe(x, y) {
    return move(x, y, dot(0,0,45,paper) +
      '<ellipse rx="20" ry="45"/><ellipse rx="45" ry="16"/>' +
      path("M-45 0h90M0-45v90M-38-24Q0-49 38-24M-38 24Q0 49 38 24") +
      dot(18,-14,6,orange) + dot(-14,32,5,orange))
  }

  function padlock(x,y) {
    return move(x,y,
      path("M-17 0v-19a17 17 0 0 1 34 0V0","none",12) +
      path("M-17 0v-19a17 17 0 0 1 34 0V0","none",7,paper) +
      path("M-30 0l9-6h52v43l-8 6h-53Z", "#cb4210",2) +
      path("M-30 0h53v43h-53Z",orange,2) +
      path("M-30 0l9-6h52l-8 6Z","#ffab77") +
      dot(-4,17,6) + path("M-4 18l-4 13h8z",ink))
  }

  // The kernel boundary, explicitly permitted network path and parent-owned Git are separate.
  figure("isolation", 488,
    cable("M188 273L432 141") +
    cable("M218 279l225 116",false) +
    plate("isolation",461,123,91,46,13) + globe(461,96) +
    number(461,22,2) + caption(461,211,"Allowed hosts") +
    group("translate(346 188) rotate(-28)",path("M-24-13H24V13H-24Z", ink) +
      path("M-11 0H11M6-5l5 5-5 5","none",3,paper)) +
    caption(345,149,"Proxy",true) +
    group("translate(0 24) scale(.895)",
    plate("isolation",184,277,164,86,23) +
    path("M20 277V134l164-86 164 86v143l-164-86Z", shade,1) +
    path("M20 277V134l164-86 164 86v143l-164-86Z", "url(#hatch-isolation)",1).replace("<path ", '<path opacity=".35" ') +
    path("M184 48v143M20 134l164-86 164 86","none",2.5) +
    machine("terminal","inside",160,239,1.18) +
    machine("repo","checkout",236,291,.84) +
    path("M20 134V277L184 363 348 277V134L184 220Z", "var(--art-glass)", 1.6) +
    dashed("M20 134l164 86 164-86M184 220v143") +
    path("M20 277V134l164 86 164-86V277","none",2) +
    path("M20 277l164 86 164-86","none",3.2) +
    repeat(4, k=> dot([20,184,348,184][k],[134,48,134,220][k],4,orange)) +
    padlock(187,335)) +
    number(165,34,1) + caption(165,402,"Agent sandbox") + caption(165,425,"Task files + scratch",true) +
    machine("branch","parent",462,383,1.27) +
    number(462,253,3) + caption(462,467,"Host Git"))

  const screen = group("matrix(.86 .42 0 .86 369 205)",
    path("M8 0l19-17h128v104l-19 18H8Z", "url(#hatch-records)",2) +
    path("M0 0h136v105H0Z",paper,2) +
    path("M0 0l19-17h136L136 0Z",shade,2) +
    path("M8 8H128V88H8Z",ink) +
    repeat(5, i=>path(`M${14+i*9} ${20+14*i}h${[106,72,27,39,60][i]}`,
      "none",6,[paper,orange,shade,orange,paper][i])) +
    dot(121,96,3.5,orange) +
    repeat(5,i=>path(`M${11+6*i} 94v4`,"none",2)))

  figure("records", 485,
    cable("M275 116L123 198V306") +
    dashed("M286 116l156 82v106") +
    dot(123,199,4,orange) + dot(442,198,4,paper) +
    machine("terminal","run",280,145,1.22) + caption(286,20,"Agent turn") +
    caption(68,188,"Local",true) + caption(502,184,"OTLP",true) +
    plate("records",146,327,137,70,19) +
    machine("database","db1",93,310,1) + machine("database","db2",197,344,.94) +
    plate("records",434,327,128,66,19) +
    path("M412 265v48l-21 12 57 28 14-6-9-11V265Z",shade,2) + screen +
    caption(146,450,"SQLite") + caption(146,472,"Task + run records",true) +
    caption(434,450,"Arize Phoenix") + caption(434,472,"Optional traces",true))
})()
