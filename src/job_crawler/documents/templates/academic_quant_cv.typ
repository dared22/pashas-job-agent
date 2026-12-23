// Classic academic/quant 1-page serif CV template harmonized with the Rystad cover letter suite.
// All dynamic content arrives via sys.inputs.data (JSON) so arbitrary symbols
// (#, $, @, *, <, >, \, C++, C#, Nordic chars) are rendered literally without markup injection.

#let data = json(bytes(sys.inputs.data))
#let compact = int(sys.inputs.at("compact_level", default: "0"))

// Backwards-compatible discrete presets when continuous layout parameters are not supplied.
#let base = if compact >= 2 {
  (
    font_size_pt: 9.1,
    leading_em: 0.44,
    section_gap_pt: 5.5,
    entry_gap_pt: 3.5,
    bullet_gap_pt: 1.5,
    margin_y_in: 0.38,
    margin_x_in: 0.48,
  )
} else if compact == 1 {
  (
    font_size_pt: 9.5,
    leading_em: 0.49,
    section_gap_pt: 7.5,
    entry_gap_pt: 4.5,
    bullet_gap_pt: 2.0,
    margin_y_in: 0.44,
    margin_x_in: 0.53,
  )
} else {
  (
    font_size_pt: 10.0,
    leading_em: 0.55,
    section_gap_pt: 9.5,
    entry_gap_pt: 6.0,
    bullet_gap_pt: 2.6,
    margin_y_in: 0.53,
    margin_x_in: 0.60,
  )
}

#let opt-float(key, fallback) = {
  if key in sys.inputs and str(sys.inputs.at(key)).trim() != "" {
    float(sys.inputs.at(key))
  } else {
    fallback
  }
}

#let font-pt = opt-float("font_size_pt", base.font_size_pt)
#let leading-em = opt-float("leading_em", base.leading_em)
#let section-pt = opt-float("section_gap_pt", base.section_gap_pt)
#let entry-pt = opt-float("entry_gap_pt", base.entry_gap_pt)
#let bullet-pt = opt-float("bullet_gap_pt", base.bullet_gap_pt)
#let margin-y-in = opt-float("margin_y_in", base.margin_y_in)
#let margin-x-in = opt-float("margin_x_in", base.margin_x_in)

// Restrained Nordic petrol-blue accent suite harmonized with clean_cover_letter.typ.
#let accent = rgb("#156082")
#let ink = rgb("#111827")
#let muted = rgb("#4B5563")
#let sep-col = rgb("#94A3B8")
#let rule-col = accent.lighten(38%)

// Enforce strict visual hierarchy: wrapped lines < bullets < entries < sections.
#let leading-pt = leading-em * font-pt
#let bullet-spacing-pt = leading-pt + bullet-pt * 0.35
#let entry-spacing-pt = calc.max(entry-pt, bullet-spacing-pt + 1.2)
#let section-spacing-pt = calc.max(section-pt, entry-spacing-pt + 2.0)

#let cfg = (
  margin_x: margin-x-in * 1in,
  margin_y: margin-y-in * 1in,
  font_size: font-pt * 1pt,
  name_size: calc.clamp(font-pt * 1.85, 14.5, 20.5) * 1pt,
  heading_size: (font-pt * 1.10) * 1pt,
  contact_size: calc.max(8.0, font-pt * 0.90) * 1pt,
  leading: leading-em * 1em,
  par_spacing: (leading-em * 0.90) * 1em,
  contact_leading: calc.clamp(leading-em * 0.78, 0.36, 0.56) * 1em,
  name_below: calc.max(3.0, section-pt * 0.50) * 1pt,
  header_below: calc.max(4.5, section-pt * 0.72) * 1pt,
  section_above: section-spacing-pt * 1pt,
  rule_above: calc.max(2.5, section-pt * 0.31) * 1pt,
  rule_below: calc.max(3.6, section-pt * 0.52) * 1pt,
  entry_gap: entry-spacing-pt * 1pt,
  bullet_gap: bullet-spacing-pt * 1pt,
  bullet_above: calc.max(2.2, leading-pt * 0.72) * 1pt,
  skill_gap: calc.max(2.2, leading-pt * 0.85) * 1pt,
  pub_gap: (leading-pt + bullet-pt * 0.65) * 1pt,
)

#set page(
  paper: "a4",
  margin: (x: cfg.margin_x, y: cfg.margin_y),
)
#set text(
  font: ("New Computer Modern", "Libertinus Serif"),
  size: cfg.font_size,
  fill: ink,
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

#let smart-quotes(s) = {
  let raw = str(s).replace(regex("([A-Za-zÆØÅæøå0-9])'([A-Za-zÆØÅæøå])"), m => m.captures.at(0) + "\u{2019}" + m.captures.at(1))
  if not raw.contains("\"") {
    return raw
  }
  let parts = raw.split("\"")
  if parts.len() < 3 {
    return raw
  }
  let pair-count = calc.quo(parts.len() - 1, 2)
  let out = parts.at(0)
  let i = 0
  while i < pair-count {
    out = out + "\u{201C}" + parts.at(2 * i + 1) + "\u{201D}" + parts.at(2 * i + 2)
    i += 1
  }
  if calc.rem(parts.len() - 1, 2) == 1 {
    out = out + "\"" + parts.at(parts.len() - 1)
  }
  out
}

#let is-safe-url(s) = {
  let t = safe-str(s)
  t != "" and not t.contains(" ") and not t.contains("\n") and not t.contains("\t")
}

#let normalize-url(s) = {
  let t = safe-str(s)
  if t == "" {
    ""
  } else if t.starts-with("http://") or t.starts-with("https://") or t.starts-with("mailto:") {
    t
  } else {
    "https://" + t
  }
}

#let link-or-text(url, body) = {
  if is-safe-url(url) {
    link(url, body)
  } else {
    body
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
  block(sticky: true, above: cfg.section_above, below: cfg.rule_below)[
    #block(below: cfg.rule_above)[
      #text(size: cfg.heading_size, weight: "bold", fill: accent)[#title]
    ]
    #line(length: 100%, stroke: 0.55pt + rule-col)
  ]
}

#let entry-header(left-content, dates) = {
  let d = safe-str(dates)
  if d == "" {
    left-content
  } else {
    let styled-date = text(fill: muted, number-type: "lining", number-width: "tabular")[#d]
    context {
      let dw = measure(styled-date).width
      if dw <= content-width * 0.35 {
        grid(
          columns: (1fr, auto),
          column-gutter: 8pt,
          align: (left, right),
          left-content,
          box(styled-date),
        )
      } else {
        stack(
          dir: ttb,
          spacing: 1.5pt,
          left-content,
          align(right, text(fill: muted, number-type: "lining", number-width: "tabular")[#breakable-text(d)]),
        )
      }
    }
  }
}

#let bullet-list(items) = {
  if items.len() > 0 {
    block(above: cfg.bullet_above, below: 0pt)[
      #list(
        tight: true,
        spacing: cfg.bullet_gap,
        indent: 0.30em,
        body-indent: 0.48em,
        marker: text(size: 0.68em, fill: accent)[•],
        ..items.map(it => breakable-text(smart-quotes(it))),
      )
    ]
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
    #text(size: cfg.name_size, weight: "bold", fill: accent)[#fit-inline(data.name)]
  ]
]

#let contact-sep = text(fill: sep-col)[  ·  ]
#let email-raw = safe-str(data.at("email", default: ""))
#let linkedin-raw = safe-str(data.at("linkedin", default: ""))
#let github-raw = safe-str(data.at("github", default: ""))
#let website-raw = safe-str(data.at("website", default: ""))

#let contact-line-1-items = (
  if non-empty(data.at("location", default: "")) { breakable-text(safe-str(data.location)) },
  if non-empty(data.at("phone", default: "")) { fit-inline(data.phone) },
  if email-raw != "" {
    let body = fit-inline(email-raw)
    if is-safe-url(email-raw) and email-raw.contains("@") {
      link("mailto:" + email-raw, body)
    } else {
      body
    }
  },
).filter(it => it != none)

#let contact-line-2-items = (
  if linkedin-raw != "" { link-or-text(normalize-url(linkedin-raw), breakable-text(linkedin-raw)) },
  if github-raw != "" { link-or-text(normalize-url(github-raw), breakable-text(github-raw)) },
  if website-raw != "" { link-or-text(normalize-url(website-raw), breakable-text(website-raw)) },
).filter(it => it != none)

#if contact-line-1-items.len() > 0 or contact-line-2-items.len() > 0 [
  #block(below: cfg.header_below)[
    #set text(size: cfg.contact_size, fill: muted)
    #set par(leading: cfg.contact_leading, spacing: 2pt)
    #if contact-line-1-items.len() > 0 [
      #contact-line-1-items.join(contact-sep)
    ]
    #if contact-line-1-items.len() > 0 and contact-line-2-items.len() > 0 [
      #linebreak()
    ]
    #if contact-line-2-items.len() > 0 [
      #contact-line-2-items.join(contact-sep)
    ]
  ]
]

// --- Profile ---
#let profile-text = safe-str(data.at("profile_summary", default: ""))
#if profile-text != "" [
  #section-heading("Profile")
  #breakable-text(smart-quotes(profile-text))
]

// --- Experience ---
#let experiences = data.at("experiences", default: ())
#if experiences.len() > 0 [
  #section-heading("Experience")
  #for (i, exp) in experiences.enumerate() {
    let role = safe-str(exp.at("role", default: ""))
    let org = safe-str(exp.at("organization", default: ""))
    let loc = safe-str(exp.at("location", default: ""))
    let dates = safe-str(exp.at("dates", default: ""))
    let bullets = exp.at("bullets", default: ()).map(b => safe-str(b.at("text", default: ""))).filter(non-empty)
    let left = {
      strong(breakable-text(role, max-w: content-width * 0.62))
      if org != "" { [, ]; breakable-text(org, max-w: content-width * 0.62) }
      if loc != "" { [, ]; text(fill: muted)[#breakable-text(loc, max-w: content-width * 0.62)] }
    }
    block(sticky: true, above: if i == 0 { 0pt } else { cfg.entry_gap }, below: 0pt)[#entry-header(left, dates)]
    bullet-list(bullets)
  }
]

// --- Projects ---
#let projects = data.at("projects", default: ())
#if projects.len() > 0 [
  #section-heading("Projects")
  #for (i, proj) in projects.enumerate() {
    let pname = safe-str(proj.at("name", default: ""))
    let tagline = safe-str(proj.at("tagline", default: ""))
    let dates = safe-str(proj.at("dates", default: ""))
    let purl = safe-str(proj.at("url", default: ""))
    let bullets = proj.at("bullets", default: ()).map(b => safe-str(b.at("text", default: ""))).filter(non-empty)
    let name-body = strong(breakable-text(pname, max-w: content-width * 0.62))
    let left = {
      if purl != "" { link-or-text(normalize-url(purl), name-body) } else { name-body }
      if tagline != "" { [, ]; emph(text(fill: muted)[#breakable-text(tagline, max-w: content-width * 0.62)]) }
    }
    block(sticky: true, above: if i == 0 { 0pt } else { cfg.entry_gap }, below: 0pt)[#entry-header(left, dates)]
    bullet-list(bullets)
  }
]

// --- Publications ---
#let publications = data.at("publications", default: ())
#if publications.len() > 0 [
  #section-heading("Publications")
  #for (i, pub) in publications.enumerate() {
    let authors = str(pub.at("authors", default: "")).trim()
    let highlight = str(pub.at("highlight_author", default: "")).trim()
    let title = str(pub.at("title", default: "")).trim()
    let venue = str(pub.at("venue", default: "")).trim()
    let pdate = str(pub.at("date", default: "")).trim()
    let status = str(pub.at("status", default: "")).trim()
    let purl = safe-str(pub.at("url", default: ""))
    let venue-parts = (venue, pdate).filter(non-empty)
    let venue-str = if venue-parts.len() > 0 { with-period(venue-parts.join(", ")) } else { "" }
    let status-str = if status != "" { with-period(status) } else { "" }
    block(above: if i == 0 { 0pt } else { cfg.pub_gap }, below: 0pt)[
      #if authors != "" {
        render-authors(authors, highlight)
        if not ends-punct(authors) { [.] }
      }
      #if title != "" {
        if authors != "" { [ ] }
        let title-body = [“#breakable-text(with-period(title))”]
        if purl != "" { link-or-text(normalize-url(purl), title-body) } else { title-body }
      }
      #if venue-str != "" {
        [ ]; breakable-text(venue-str)
      }
      #if status-str != "" {
        [ ]; emph(text(fill: muted)[#breakable-text(status-str)])
      }
    ]
  }
]

// --- Education ---
#let education = data.at("education", default: ())
#if education.len() > 0 [
  #section-heading("Education")
  #for (i, ed) in education.enumerate() {
    let degree = safe-str(ed.at("degree", default: ""))
    let inst = safe-str(ed.at("institution", default: ""))
    let loc = safe-str(ed.at("location", default: ""))
    let dates = safe-str(ed.at("dates", default: ""))
    let highlights = ed.at("highlights", default: ()).map(h => safe-str(h)).filter(non-empty)
    let left = {
      strong(breakable-text(degree, max-w: content-width * 0.62))
      if inst != "" { [, ]; breakable-text(inst, max-w: content-width * 0.62) }
      if loc != "" { [, ]; text(fill: muted)[#breakable-text(loc, max-w: content-width * 0.62)] }
    }
    block(sticky: true, above: if i == 0 { 0pt } else { cfg.entry_gap }, below: 0pt)[#entry-header(left, dates)]
    bullet-list(highlights)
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
    let cat = str(grp.at("category", default: "")).trim()
    let items = grp.at("items", default: ()).map(x => str(x).trim()).filter(non-empty)
    block(above: if i == 0 { 0pt } else { cfg.skill_gap }, below: 0pt)[
      #if cat != "" { strong(breakable-text(cat + ":")) }
      #if cat != "" { [ ] }
      #breakable-text(items.join(", "))
    ]
  }
]

// --- Additional ---
#let join-additional(val) = {
  if type(val) == array {
    let items = val.map(x => safe-str(x)).filter(non-empty)
    let out = ""
    for (i, item) in items.enumerate() {
      if i == 0 {
        out = item
      } else if ends-punct(out) or out.ends-with(";") {
        out = out + " " + item
      } else {
        out = out + "; " + item
      }
    }
    out
  } else {
    safe-str(val).replace(regex("([.!?]);\\s+"), m => m.captures.at(0) + " ")
  }
}
#let additional-text = join-additional(data.at("additional", default: ""))
#if additional-text != "" [
  #section-heading("Additional")
  #breakable-text(smart-quotes(additional-text))
]
