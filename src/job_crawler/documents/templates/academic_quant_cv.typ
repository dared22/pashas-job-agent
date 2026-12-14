// Classic academic/quant 1-page serif CV template.
// All dynamic content arrives via sys.inputs.data (JSON) so arbitrary symbols
// (#, $, @, *, <, >, \, C++, C#, Nordic chars) are rendered literally without markup injection.

#let data = json(bytes(sys.inputs.data))
#let compact = int(sys.inputs.at("compact_level", default: "0"))

#let cfg = if compact >= 2 {
  (
    margin_x: 12mm,
    margin_y: 9.5mm,
    font_size: 9.1pt,
    name_size: 15.5pt,
    heading_size: 10.2pt,
    contact_size: 8.5pt,
    leading: 0.44em,
    par_spacing: 0.40em,
    name_below: 4pt,
    section_above: 5.5pt,
    rule_above: 2.2pt,
    rule_below: 3.5pt,
    entry_gap: 3.5pt,
    bullet_gap: 1.4pt,
    bullet_above: 2.5pt,
    skill_gap: 1.8pt,
  )
} else if compact == 1 {
  (
    margin_x: 13.5mm,
    margin_y: 11mm,
    font_size: 9.5pt,
    name_size: 16.5pt,
    heading_size: 10.6pt,
    contact_size: 8.8pt,
    leading: 0.48em,
    par_spacing: 0.45em,
    name_below: 5pt,
    section_above: 7.5pt,
    rule_above: 2.8pt,
    rule_below: 4.5pt,
    entry_gap: 4.5pt,
    bullet_gap: 2pt,
    bullet_above: 3.2pt,
    skill_gap: 2.3pt,
  )
} else {
  (
    margin_x: 15.5mm,
    margin_y: 13.5mm,
    font_size: 9.8pt,
    name_size: 18.5pt,
    heading_size: 11pt,
    contact_size: 9.2pt,
    leading: 0.54em,
    par_spacing: 0.50em,
    name_below: 6pt,
    section_above: 9.5pt,
    rule_above: 3.5pt,
    rule_below: 5.5pt,
    entry_gap: 6pt,
    bullet_gap: 2.6pt,
    bullet_above: 4pt,
    skill_gap: 2.8pt,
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

#let ends-punct(s) = {
  let t = safe-str(s)
  t.ends-with(".") or t.ends-with("?") or t.ends-with("!")
}

#let with-period(s) = {
  let t = safe-str(s)
  if t == "" { "" } else if ends-punct(t) { t } else { t + "." }
}

#let section-heading(title) = {
  v(cfg.section_above, weak: true)
  block(sticky: true, below: cfg.rule_below)[
    #text(size: cfg.heading_size, weight: "bold")[#title]
    #v(cfg.rule_above, weak: true)
    #line(length: 100%, stroke: 0.45pt + black)
  ]
}

#let entry-header(left-content, dates) = {
  let d = safe-str(dates)
  if d == "" {
    left-content
  } else {
    context {
      let dw = measure([#d]).width
      if dw <= content-width * 0.35 {
        grid(
          columns: (1fr, auto),
          column-gutter: 8pt,
          align: (left, right),
          left-content,
          box[#d],
        )
      } else {
        stack(
          dir: ttb,
          spacing: 1.5pt,
          left-content,
          align(right, breakable-text(d)),
        )
      }
    }
  }
}

#let bullet-list(items) = {
  if items.len() > 0 {
    v(cfg.bullet_above, weak: true)
    list(
      tight: true,
      spacing: cfg.bullet_gap,
      indent: 0.35em,
      body-indent: 0.45em,
      marker: text(size: 0.8em)[•],
      ..items.map(it => breakable-text(it)),
    )
  }
}

#let render-authors(authors, highlight) = {
  let a = str(authors).trim()
  let h = str(highlight).trim()
  if h == "" or not a.contains(h) {
    breakable-text(a)
  } else {
    let parts = a.split(h)
    for (i, part) in parts.enumerate() {
      if i > 0 { strong(breakable-text(h)) }
      breakable-text(part)
    }
  }
}

// --- Header ---
#if non-empty(data.at("name", default: "")) [
  #block(below: cfg.name_below)[
    #text(size: cfg.name_size, weight: "bold")[#fit-inline(data.name)]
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
  data.at("website", default: ""),
).filter(non-empty).map(s => safe-str(s))

#if contact-line-1-items.len() > 0 or contact-line-2.len() > 0 [
  #block(below: cfg.section_above * 0.7)[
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

// --- Profile ---
#let profile-text = safe-str(data.at("profile_summary", default: ""))
#if profile-text != "" [
  #section-heading("Profile")
  #breakable-text(profile-text)
]

// --- Experience ---
#let experiences = data.at("experiences", default: ())
#if experiences.len() > 0 [
  #section-heading("Experience")
  #for (i, exp) in experiences.enumerate() {
    if i > 0 { v(cfg.entry_gap, weak: true) }
    let role = safe-str(exp.at("role", default: ""))
    let org = safe-str(exp.at("organization", default: ""))
    let loc = safe-str(exp.at("location", default: ""))
    let dates = safe-str(exp.at("dates", default: ""))
    let bullets = exp.at("bullets", default: ()).map(b => safe-str(b.at("text", default: ""))).filter(non-empty)
    let left = {
      strong(breakable-text(role, max-w: content-width * 0.60))
      if org != "" { [, ]; breakable-text(org, max-w: content-width * 0.60) }
      if loc != "" { [, ]; breakable-text(loc, max-w: content-width * 0.60) }
    }
    block(sticky: true, below: 0pt)[#entry-header(left, dates)]
    bullet-list(bullets)
  }
]

// --- Publications ---
#let publications = data.at("publications", default: ())
#if publications.len() > 0 [
  #section-heading("Publications")
  #for (i, pub) in publications.enumerate() {
    if i > 0 { v(cfg.bullet_gap * 1.4, weak: true) }
    let authors = str(pub.at("authors", default: "")).trim()
    let highlight = str(pub.at("highlight_author", default: "")).trim()
    let title = str(pub.at("title", default: "")).trim()
    let venue = str(pub.at("venue", default: "")).trim()
    let pdate = str(pub.at("date", default: "")).trim()
    let status = str(pub.at("status", default: "")).trim()
    let venue-parts = (venue, pdate).filter(non-empty)
    let venue-str = if venue-parts.len() > 0 { with-period(venue-parts.join(", ")) } else { "" }
    let status-str = if status != "" { with-period(status) } else { "" }
    block[
      #if authors != "" {
        render-authors(authors, highlight)
        if not ends-punct(authors) { [.] }
      }
      #if title != "" {
        if authors != "" { [ ] }
        [“]; breakable-text(with-period(title)); [”]
      }
      #if venue-str != "" {
        [ ]; breakable-text(venue-str)
      }
      #if status-str != "" {
        [ ]; emph(breakable-text(status-str))
      }
    ]
  }
]

// --- Education ---
#let education = data.at("education", default: ())
#if education.len() > 0 [
  #section-heading("Education")
  #for (i, ed) in education.enumerate() {
    if i > 0 { v(cfg.entry_gap, weak: true) }
    let degree = safe-str(ed.at("degree", default: ""))
    let inst = safe-str(ed.at("institution", default: ""))
    let loc = safe-str(ed.at("location", default: ""))
    let dates = safe-str(ed.at("dates", default: ""))
    let highlights = ed.at("highlights", default: ()).map(h => safe-str(h)).filter(non-empty)
    let left = {
      strong(breakable-text(degree, max-w: content-width * 0.60))
      if inst != "" { [, ]; breakable-text(inst, max-w: content-width * 0.60) }
      if loc != "" { [, ]; breakable-text(loc, max-w: content-width * 0.60) }
    }
    block(sticky: true, below: 0pt)[#entry-header(left, dates)]
    bullet-list(highlights)
  }
]

// --- Projects ---
#let projects = data.at("projects", default: ())
#if projects.len() > 0 [
  #section-heading("Projects")
  #for (i, proj) in projects.enumerate() {
    if i > 0 { v(cfg.entry_gap, weak: true) }
    let pname = safe-str(proj.at("name", default: ""))
    let tagline = safe-str(proj.at("tagline", default: ""))
    let dates = safe-str(proj.at("dates", default: ""))
    let bullets = proj.at("bullets", default: ()).map(b => safe-str(b.at("text", default: ""))).filter(non-empty)
    let left = {
      strong(breakable-text(pname, max-w: content-width * 0.60))
      if tagline != "" { [, ]; breakable-text(tagline, max-w: content-width * 0.60) }
    }
    block(sticky: true, below: 0pt)[#entry-header(left, dates)]
    bullet-list(bullets)
  }
]

// --- Skills ---
#let raw-skills = data.at("skills", default: ())
#let valid-skills = raw-skills.filter(g => {
  let items = g.at("items", default: ()).map(x => str(x).trim()).filter(non-empty)
  items.len() > 0
})
#if valid-skills.len() > 0 [
  #section-heading("Skills")
  #for (i, grp) in valid-skills.enumerate() {
    if i > 0 { v(cfg.skill_gap, weak: true) }
    let cat = str(grp.at("category", default: "")).trim()
    let items = grp.at("items", default: ()).map(x => str(x).trim()).filter(non-empty)
    block(spacing: cfg.skill_gap)[
      #if cat != "" { strong(breakable-text(cat + ":")) }
      #if cat != "" { [ ] }
      #breakable-text(items.join(", "))
    ]
  }
]

// --- Additional ---
#let additional-text = safe-str(data.at("additional", default: ""))
#if additional-text != "" [
  #section-heading("Additional")
  #breakable-text(additional-text)
]
