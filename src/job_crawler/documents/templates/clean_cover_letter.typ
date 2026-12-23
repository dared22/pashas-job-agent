// Classic academic/quant 1-page serif cover letter template.
// All dynamic content arrives via sys.inputs.data (JSON) so arbitrary symbols
// (#, $, @, *, <, >, \, C++, C#, Nordic chars) are rendered literally without markup injection.

#let data = json(bytes(sys.inputs.data))
#let compact = int(sys.inputs.at("compact_level", default: "0"))

#let cfg = if compact >= 2 {
  (
    margin_x: 16mm,
    margin_y: 13mm,
    font_size: 9.5pt,
    name_size: 16pt,
    contact_size: 8.8pt,
    leading: 0.54em,
    par_spacing: 0.72em,
    block_gap: 8pt,
  )
} else if compact == 1 {
  (
    margin_x: 18mm,
    margin_y: 15.5mm,
    font_size: 10pt,
    name_size: 17pt,
    contact_size: 9pt,
    leading: 0.58em,
    par_spacing: 0.85em,
    block_gap: 10pt,
  )
} else {
  (
    margin_x: 24mm,
    margin_y: 22mm,
    font_size: 11.5pt,
    name_size: 19pt,
    contact_size: 10pt,
    leading: 0.72em,
    par_spacing: 1.15em,
    block_gap: 15pt,
  )
}

#set page(
  paper: "a4",
  margin: (x: cfg.margin_x, y: cfg.margin_y),
)
#set text(
  font: ("New Computer Modern", "Libertinus Serif"),
  size: cfg.font_size,
  fill: black,
  hyphenate: false,
)
#set par(
  leading: cfg.leading,
  spacing: cfg.par_spacing,
  justify: false,
)

#let content-width = 210mm - 2 * cfg.margin_x

#let safe-str(val) = if val == none { "" } else { str(val).trim() }

#let non-empty(s) = safe-str(s) != ""

#let fit-inline(s, max-w: content-width) = {
  let t = safe-str(s)
  context {
    let content = box[#t]
    let w = measure(content).width
    if w > max-w and w > 0pt {
      let ratio = (max-w / w) * 100%
      scale(x: ratio, y: ratio, reflow: true, content)
    } else {
      content
    }
  }
}

#let breakable-text(s, max-w: content-width) = {
  let parts = str(s).split(" ")
  for (idx, tok) in parts.enumerate() {
    if idx > 0 { [ ] }
    context {
      if measure([#tok]).width <= max-w {
        [#tok]
      } else {
        let cs = tok.clusters()
        let i = 0
        while i < cs.len() {
          let end = calc.min(i + 4, cs.len())
          box[#cs.slice(i, end).join()]
          if end < cs.len() { sym.zws }
          i = end
        }
      }
    }
  }
}

// --- Header ---
#let candidate-name = safe-str(data.at("name", default: ""))
#if candidate-name != "" [
  #block(below: 5.5pt)[
    #text(size: cfg.name_size, weight: "bold")[#fit-inline(candidate-name)]
  ]
]

#let contact-line-1-items = (
  if non-empty(data.at("location", default: "")) { breakable-text(safe-str(data.location)) },
  if non-empty(data.at("phone", default: "")) { fit-inline(data.phone) },
  if non-empty(data.at("email", default: "")) { fit-inline(data.email) },
).filter(it => it != none)

#let contact-line-2 = (
  data.at("linkedin", default: ""),
  data.at("github", default: ""),
).filter(non-empty).map(s => str(s).trim())

#if contact-line-1-items.len() > 0 or contact-line-2.len() > 0 [
  #block(below: 7pt)[
    #set text(size: cfg.contact_size)
    #set par(leading: 0.42em, spacing: 2pt)
    #if contact-line-1-items.len() > 0 [
      #contact-line-1-items.join([  |  ])
    ]
    #if contact-line-1-items.len() > 0 and contact-line-2.len() > 0 [
      #linebreak()
    ]
    #if contact-line-2.len() > 0 [
      #breakable-text(contact-line-2.join("  |  "))
    ]
  ]
]

#line(length: 100%, stroke: 0.45pt + black)
#v(cfg.block_gap)

// --- Date & Recipient ---
#let date-str = str(data.at("date_str", default: "")).trim()
#let company = str(data.at("recipient_company", default: "")).trim()
#let role = str(data.at("recipient_role", default: "")).trim()

#if date-str != "" [
  #block(below: cfg.block_gap * 0.7)[#breakable-text(date-str)]
]

#if company != "" or role != "" [
  #block(below: cfg.block_gap)[
    #if company != "" [
      #strong(breakable-text(company))
    ]
    #if company != "" and role != "" [
      #linebreak()
    ]
    #if role != "" [
      Re: #breakable-text(role)
    ]
  ]
]

// --- Salutation ---
#let salutation = str(data.at("salutation", default: "")).trim()
#if salutation != "" [
  #block(below: cfg.block_gap * 0.75)[#breakable-text(salutation)]
]

// --- Body Paragraphs ---
#let paragraphs = data.at("paragraphs", default: ()).map(p => str(p).trim()).filter(non-empty)
// Keep a visible gap beyond normal line leading, even when the previous
// paragraph ends on a full line. Avoid adding extra space at page breaks.
#for para in paragraphs {
  block(above: cfg.leading + cfg.par_spacing, below: 0pt, breakable: true)[
    #breakable-text(para)
  ]
}

// --- Sign-off ---
#let sign-off = str(data.at("sign_off", default: "")).trim()
#let sig-name = str(data.at("signature_name", default: "")).trim()
#let final-sig = if sig-name != "" { sig-name } else { candidate-name }

#if sign-off != "" or final-sig != "" [
  #block(above: cfg.leading + cfg.par_spacing)[
    #if sign-off != "" [
      #breakable-text(sign-off)
      #v(cfg.block_gap * 0.8)
    ]
    #if final-sig != "" [
      #strong(breakable-text(final-sig))
    ]
  ]
]
