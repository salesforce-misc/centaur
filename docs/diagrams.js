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

  function figure(id, height, art, width=580) {
    document.getElementById(id).innerHTML = `<svg viewBox="0 0 ${width} ${height}" aria-hidden="true"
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

  // Each stop is one quarter of the viewBox. Only the ticket travels between them.
  const stop = i => 140 + 280*i
  const metal = "var(--art-metal)"
  const stations = ["document","code","check","branch"].map((icon,i) =>
    move(stop(i),0,
      cable("M-52 116H-76Q-92 116-92 132V167",false) +
      cable("M-44 127H-69Q-80 127-80 138V167",false) +
      path("M-99 147H-73V154H-99Z",shade) + dot(-86,150.5,1.4) +
      path("M-44 120H44V172H-44Z", "url(#hatch-handoff-art)") +
      path("M68 118H85V162H68Z",shade) +
      path("M85 118L94 113V162H85Z","url(#hatch-handoff-art)") +
      path("M68 118L77 113H94L85 118Z",paper) +
      path("M78 115V92H84V115Z",metal) +
      `<g class="signal-${i}">${path("M71 94V81a10 10 0 0 1 20 0V94Z","var(--lamp, var(--art-shade))",2)}</g>` +
      path("M69 94H93V100H69ZM76 79V86",paper,2) +
      machine(icon,"handoff-"+i,0,109,1.24)))
    .join("")

  const roller = path("M0 0L18-27Q24-31 29-27L11 0Z",shade,1.25) +
    path("M4-1L21-26","none",2.6,paper) + path("M9-1L26-26","none",1,metal)
  const track =
    repeat(4,i=>move(stop(i),207,repeat(2,j=>move(j*124 - 62,0,
      path("M-10 0H10V18H-10Z",shade) + path("M10 0H16V14L10 18Z",ink) +
      path("M-15 17H15V22H-15Z",paper) + dot(0,11,1.8))))) +
    path("M32 182L50 155H1087Q1107 156 1098 177L1080 204H32Z",ink,2) +
    path("M42 162L50 152H1080L1091 161Z",paper) +
    repeat(76,i=>move(24+i*14,188,roller)) +
    path("M34 186H1072A13 13 0 0 1 1072 212H34A13 13 0 0 1 34 186Z",shade,2) +
    path("M40 190H1066M40 208H1066","none",1) +
    repeat(2,i=>move(34 + i*1038,199,dot(0,0,11,paper)+dot(0,0,6,ink)+dot(0,0,3,orange))) +
    repeat(4,i=>move(stop(i),199,
      path("M-74-6H74V6H-74Z",paper) + repeat(8,j=>dot(j*19-66.5,0,1.9,metal)))) +
    repeat(3,i=>move(280 + i*280,199,
      path("M-31-8H31V8H-31Z",ink) +
      repeat(3,j=>path(`M${j*15-19} -5l5 5-5 5`,"none",3,orange))))

  const ticket = `<g class="handoff-ticket">` + move(stop(0),175,
    path("M-68 15H60L77-9H-51Z",ink) +
    path("M-56-24H58L68-30H-46ZM58-24L68-30V10L58 16Z","url(#hatch-handoff-art)") +
    path("M-58-24H58V16H-58Z",orange,2) +
    path("M-48-16V8M-44-16V8M44-16V8M48-16V8","none",2,"#24241f") +
    `<text text-anchor="middle" y="3" font-family="var(--mono)" font-weight="700"
      font-size="21" fill="#24241f" stroke="none">CLI-42</text>`) + "</g>"

  figure("handoff-art",238,stations + track + ticket,1120)

  // A call travels from the harness to one station. Only calls with context carry an envelope.
  const ports = [
    ["plan", "Plan", "document"], ["implement", "Implement", "code"],
    ["verify", "Verify", "check"], ["land", "Land", "branch"]
  ]
  const routes = ports.map(([name, label, icon], i) => {
    const x = 80 + 160*i
    const bend = Math.sign(x - 320) * 20
    const wire = `M320 148 V154 Q320 174 ${320+bend} 174 H${x-bend} Q${x} 174 ${x} 194 V210`
    return `<g class="steer-port" data-tool="${name}">` +
      path(wire+"V246", "none", 3, "var(--art-metal)") +
      `<g class="steer-live">${cable(wire+"V246")}</g>` +
      `<g class="steer-machine">${machine(icon, "steer-"+name, x, 307, 1.03)}</g>` +
      caption(x, 380, label) +
      `<g class="steer-envelope" style="offset-path:path('${wire}')">` +
        path("M-22-14H22V14H-22Z", orange, 2, "#24241f") +
        path("M-22-14L0 3L22-14M-22 14L-5-1M22 14L5-1","none",2,"#24241f") +
      "</g></g>"
  })
  figure("steer-art", 400,
    routes.join("") +
    path("M184 75H251M389 75H442", "none", 1.5, "var(--art-metal)") +
    dot(184,75,3) + dot(442,75,3) +
    `<g class="steer-host">${machine("terminal","steer-host",320,108,1.14)}` +
    caption(172,82,"Your harness",false,"end") + "</g>" +
    move(540,75,
      path("M-86-36H86V36H-86Z",paper,2) +
      path("M-86-36H-78V36H-86Z",orange) +
      caption(4,-4,"CLI-42") + caption(4,23,"AC-1 · AC-2",true)),
    640)

  // The route through the graph can change without moving any of its stations.
  const nodeInk = "var(--node-stroke, var(--art-ink))"
  const edgeInk = "var(--edge-stroke, var(--art-ink))"
  const graphLabel = (x,y,label) => group(`translate(${x} ${y}) scale(1.18)`,caption(0,0,label))
  function graphNode(key, y, label, symbol) {
    const outline = symbol ? "M-132-22H132V22H-132Z" : "M-148 0L-123-23H123L148 0L123 23H-123Z"
    const face = path(outline, "var(--node-fill, var(--art-face))", 2.3, nodeInk)
    const plate = move(0,4,path(outline,"url(#hatch-topology-art)",1.8,nodeInk))
    const icon = symbol
      ? move(-107,0,`<g class="role-icon">${path(symbol,"none",2.7,nodeInk)}</g>` +
          `<text class="role-model" y="8" stroke="none" text-anchor="middle"></text>` +
          path("M23-13V13","none",1.4,metal))
      : dot(-104,0,4,orange) + dot(104,0,4,orange)
    return `<g data-node="${key}">` +
      move(275,y,plate + face + icon + graphLabel(symbol ? 24 : 0,8,label)) + "</g>"
  }
  function graphEdge(key, route, x, y, angle, label="") {
    return `<g data-edge="${key}">` + path(route,"none",3,edgeInk) +
      group(`translate(${x} ${y}) rotate(${angle})`,path("M-6-10L0 0L6-10Z",edgeInk,1.6,edgeInk)) +
      label + "</g>"
  }
  figure("topology-art", 566,
    graphEdge("prepare-tests","M275 61V90",275,90,0) +
    graphEdge("tests-author","M275 144V173",275,173,0,graphLabel(310,167,"Yes")) +
    graphEdge("tests-implement","M423 117H489Q506 117 506 134V264Q506 281 489 281H411",
      411,281,90,graphLabel(463,104,"No")) +
    graphEdge("author-implement","M275 225V255",275,255,0) +
    graphEdge("implement-review","M275 307V337",275,337,0) +
    graphEdge("review-retry","M275 389V418",275,418,0) +
    graphEdge("retry-tests","M127 445H61Q44 445 44 428V134Q44 117 61 117H123",
      123,117,-90,graphLabel(87,475,"Yes")) +
    graphEdge("retry-commit","M275 472V501",275,501,0,graphLabel(308,495,"No")) +
    graphNode("prepare",35,"Prepare checkout","M-12-8H-3L0-5H12V9H-12ZM-12-2H12") +
    graphNode("tests",117,"Tests required?") +
    graphNode("author",199,"Test author","M-11-6L-4 0L-11 6M0 6H10") +
    graphNode("implement",281,"Implementer","M-7-5L-12 0L-7 5M7-5L12 0L7 5M3-9L-3 9") +
    graphNode("review",363,"Reviewer","M4-2a7 7 0 1 1-14 0a7 7 0 1 1 14 0M2 3L10 11") +
    graphNode("retry",445,"Retry?") +
    graphNode("commit",527,"Commit locally","M-12 0H-6M6 0H12M6 0a6 6 0 1 1-12 0a6 6 0 1 1 12 0"),
    550)

  function layerNote(n,x,y,title,note,rise=0) {
    const lead = `M${x} ${y-rise}l${rise*2} ${rise}H399`
    return path(lead,"none",4,paper) + path(lead) +
      dot(x,y-rise,3.5,orange) + number(399,y,n) +
      caption(425, y+5, title, false, "start") +
      caption(425, y+26, note, true, "start")
  }

  // The team's instructions, skills, hooks and agent definitions surround the runtime.
  const modulePanel = (x, symbol) => move(x,34,
    path("M-31-23H31V23H-31Z",paper,1.7) + dot(-26,-18,1) + dot(26,18,1) + symbol)
  const outer = plate("layers",197,166,172,83,19) +
    path("M25 96L197 10L369 96V166L197 80L25 166Z",shade,2.2) +
    path("M25 96L197 10L369 96L361 100L197 18L33 100Z",orange) +
    path("M197 18V80M25 96V166M369 96V166","none",2) +
    group("matrix(1 -.5 0 1 25 96)",
      modulePanel(49,path("M-12-16H4L12-8V16H-12ZM4-16V-8H12M-6-3H6M-6 3H6M-6 9H1",paper,2)) +
      modulePanel(124,path("M-7-9L-16 0L-7 9M7-9L16 0L7 9","none",3) +
        path("M4-13L-4 13","none",4,orange))) +
    group("matrix(1 .5 0 1 197 10)",
      modulePanel(48,path("M0-10V-5C0 3 12 0 12 8C12 20-11 20-11 6","none",3) +
        dot(0,-11,5,orange) + path("M-15 10L-11 4L-6 10",ink)) +
      modulePanel(123,path("M-16-8H16V13H-16ZM0-8V-14M-10 17H10","none",2.4) +
        dot(0,-14,3,orange) + dot(-6,2,3) + dot(6,2,3)))

  // The coding tool runs its own loop around the model, above its context and tools.
  const inner = path("M80 153V176L189 231H205L314 176V153Z", shade,2) +
    path("M80 153L189 98H205L314 153L205 208H189Z",paper,2) +
    path("M189 208V231M205 208V231M87 162L182 210M212 210L307 162","none",1) +
    group("matrix(1 .505 0 1 80 153)",caption(55,18,"Context",true)) +
    group("matrix(1 -.505 0 1 205 208)",caption(55,18,"Tools",true)) +
    path("M114 160Q101 152 118 144L172 117M280 146Q293 154 276 162L222 189","none",3) +
    path("M169 112H182L175 122ZM225 194H212L219 184Z",ink) +
    path("M138 144V159L197 188L256 159V144Z", "url(#hatch-layers)",2) +
    path("M138 144L197 115L256 144L197 173Z", orange,2.3) +
    repeat(7,i=>path(`M${146+i*7} ${156+i*3.45}v8l-5 3M${248-i*7} ${156+i*3.45}v8l5 3`,"none",2)) +
    path("M158 144L197 125L236 144L197 163Z",ink) +
    `<text x="197" y="150" text-anchor="middle" stroke="none" fill="${paper}" font-size="17" font-weight="750">LLM</text>`

  // MCP bridges two separate systems. centaur owns its own workflows, state and Git.
  const link = cable("M197 266V382") +
    repeat(2,i=>move(197,278+i*79,
      path("M-12-7H12V7H-12Z",paper,2) + path("M-12-3H12M-12 3H12"))) +
    move(197,315,path("M-43-17H43V17H-43Z",ink,2) +
      dot(-35,0,2.5,orange) + dot(35,0,2.5,orange) +
      `<text y="7" text-anchor="middle" stroke="none" fill="${paper}" font-size="20" font-weight="700">MCP</text>`)

  figure("layers", 549,
    plate("layers",197,428,172,83,21) + link +
    cable("M112 418L197 378L282 418L197 462Z") +
    machine("code","workflow",112,418,.86) +
    machine("database","state",282,418,.86) +
    machine("branch","git",197,462,.8) +
    outer + inner +
    layerNote(1,358,109,"Outer harness","Skills + hooks") +
    layerNote(2,306,206,"Inner harness","Agent loop",35) +
    layerNote(3,360,439,"centaur","Local workflows"))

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

  // Reference checkouts are read-only during planning, plan review and discovery.
  const refLabel = (x, y, text) => group(`translate(${x} ${y}) scale(1.26)`, caption(0,0,text))
  const references = ["Handbook", "Shared library", "Example service"].map((label,i) => {
    const x = 104 + 216*i
    return refLabel(x,26,label) + dashed(`M${x} 147V202`) +
      machine("repo","reference-"+i,x,117,.96) + dot(x,202,6,orange)
  })
  const readers = [["Planning","document"], ["Discovery","search"]].map(([label,icon],i) => {
    const x = 178 + 284*i
    return dot(x,202,7,paper) + dot(x,202,3,orange) +
      dashed(`M${x} 211V246`) + move(x,246,path("M-9-7L0 4L9-7", "none",3)) +
      machine(icon,"reference-"+icon,x,352,1.13) + refLabel(x,431,label)
  })
  figure("references", 444,
    cable("M104 202H536",false) + references.join("") +
    move(320,202,
      path("M-92-23H92V23H-92Z",paper,2) +
      group("translate(-69 0) scale(.38)",padlock(0,0)) +
      refLabel(17,8,"Read only")) +
    readers.join(""), 640)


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
