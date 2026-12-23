// Rystad-inspired 1-page cover letter template with continuous auto-fitting.
// Clean sans-serif header/metadata in Nordic petrol blue (#156082) paired with classic serif body.
// All dynamic content arrives via sys.inputs.data (JSON) so arbitrary symbols
// (#, $, @, *, <, >, \, C++, C#, Nordic chars) are rendered literally without markup injection.

#let data = json(bytes(sys.inputs.data))
#let compact = int(sys.inputs.at("compact_level", default: "0"))

// Backwards-compatible discrete presets when continuous layout parameters are not supplied.
#let base = if compact >= 2 {
  (
    font_size_pt: 9.4,
    leading_em: 0.52,
    par_spacing_em: 0.78,
    block_gap_pt: 8.0,
    margin_y_mm: 15.0,
    margin_x_mm: 18.0,
  )
} else if compact == 1 {
  (
    font_size_pt: 10.1,
    leading_em: 0.58,
    par_spacing_em: 0.90,
    block_gap_pt: 9.5,
    margin_y_mm: 19.0,
    margin_x_mm: 21.0,
  )
} else {
  (
    font_size_pt: 10.8,
    leading_em: 0.66,
    par_spacing_em: 1.05,
    block_gap_pt: 11.0,
    margin_y_mm: 24.0,
    margin_x_mm: 24.0,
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
#let par-spacing-em = opt-float("par_spacing_em", base.par_spacing_em)
#let block-pt = opt-float("block_gap_pt", base.block_gap_pt)
#let margin-y-mm = opt-float("margin_y_mm", base.margin_y_mm)
#let margin-x-mm = opt-float("margin_x_mm", base.margin_x_mm)

#let accent = rgb("#156082")
#let ink = rgb("#111827")
#let muted = rgb("#4B5563")
#let sep-col = rgb("#94A3B8")
#let rule-col = accent.lighten(62%)

#let sans-font = ("Arial", "Helvetica Neue", "Helvetica", "Libertinus Serif")
#let serif-font = ("Times New Roman", "Charter", "Libertinus Serif")

#let cfg = (
  margin_x: margin-x-mm * 1mm,
  margin_y: margin-y-mm * 1mm,
  font_size: font-pt * 1pt,
  name_size: calc.clamp(font-pt * 1.66, 15.0, 19.0) * 1pt,
  meta_size: calc.clamp(font-pt + 0.35, 9.4, 11.8) * 1pt,
  contact_size: calc.clamp(font-pt * 0.80, 7.8, 9.0) * 1pt,
  leading: leading-em * 1em,
  par_spacing: par-spacing-em * 1em,
  block_gap: block-pt * 1pt,
  meta_gap: calc.max(3.0, block-pt * 0.42) * 1pt,
  sig_gap: calc.max(6.5, block-pt * 0.82) * 1pt,
)

#set page(
  paper: "a4",
  margin: (x: cfg.margin_x, y: cfg.margin_y),
)
#set text(
  font: serif-font,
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

#let link-or-text(url, body) = {
  if is-safe-url(url) {
    link(url, body)
  } else {
    body
  }
}

#let norm-sig-key(s) = {
  lower(safe-str(s).replace(",", "").replace(".", "").replace(";", "").replace("!", "").replace(":", "").replace("  ", " ").trim())
}

#let strip-trailing-punct(s) = {
  let out = safe-str(s)
  while out.len() > 0 and (out.ends-with(".") or out.ends-with(",") or out.ends-with(";") or out.ends-with("!") or out.ends-with(":")) {
    out = out.slice(0, out.len() - 1).trim()
  }
  out
}

#let strip-inline-name(line, name) = {
  let target = safe-str(name)
  if target == "" {
    return line
  }
  let stripped-line = strip-trailing-punct(line)
  let low-line = lower(stripped-line)
  let low-target = lower(target)
  if low-line == low-target {
    return ""
  }
  for sep in (", ", " ") {
    let suffix = sep + low-target
    if low-line.ends-with(suffix) {
      let cut = stripped-line.len() - suffix.len()
      let prefix = strip-trailing-punct(stripped-line.slice(0, cut))
      if prefix != "" {
        return prefix + ","
      }
      return ""
    }
  }
  line
}

#let dedupe-sign-off(raw-sign-off, final-sig, candidate-name) = {
  let cleaned = safe-str(raw-sign-off)
  if cleaned == "" {
    return ""
  }
  let target-a = norm-sig-key(final-sig)
  let target-b = norm-sig-key(candidate-name)
  let lines = cleaned.split("\n").map(l => l.trim()).filter(l => l != "")
  while lines.len() > 0 {
    let last-k = norm-sig-key(lines.at(lines.len() - 1))
    if (target-a != "" and last-k == target-a) or (target-b != "" and last-k == target-b) {
      lines = lines.slice(0, lines.len() - 1)
    } else {
      break
    }
  }
  if lines.len() > 0 {
    let last = lines.at(lines.len() - 1)
    last = strip-inline-name(last, final-sig)
    last = strip-inline-name(last, candidate-name)
    if last == "" {
      lines = lines.slice(0, lines.len() - 1)
    } else {
      lines.at(lines.len() - 1) = last
    }
  }
  lines.join("\n")
}

// --- Rystad Header (Sans-Serif Petrol Blue Name + Subtle Clickable Contact Bar) ---
#let candidate-name = safe-str(data.at("name", default: ""))
#if candidate-name != "" [
  #block(below: 3.5pt)[
    #text(font: sans-font, size: cfg.name_size, weight: "regular", fill: accent)[#fit-inline(candidate-name)]
  ]
]

#let contact-sep = text(fill: sep-col)[  ·  ]
#let email-raw = safe-str(data.at("email", default: ""))
#let linkedin-raw = safe-str(data.at("linkedin", default: ""))
#let github-raw = safe-str(data.at("github", default: ""))

#let contact-items = (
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
  if linkedin-raw != "" {
    link-or-text(normalize-url(linkedin-raw), breakable-text(linkedin-raw))
  },
  if github-raw != "" {
    link-or-text(normalize-url(github-raw), breakable-text(github-raw))
  },
).filter(it => it != none)

#if contact-items.len() > 0 [
  #block(below: 6pt)[
    #set text(font: sans-font, size: cfg.contact_size, fill: muted)
    #set par(leading: 0.45em, spacing: 2pt)
    #contact-items.join(contact-sep)
  ]
]

#line(length: 100%, stroke: 0.5pt + rule-col)
#v(cfg.block_gap * 0.95)

// --- Rystad Metadata Block (Sans-Serif: Date -> Bold Company -> Application Subject) ---
#let date-str = safe-str(data.at("date_str", default: ""))
#let company = safe-str(data.at("recipient_company", default: ""))
#let role = safe-str(data.at("recipient_role", default: ""))
#let raw-subject = safe-str(data.at("subject_line", default: ""))
#let subject = if raw-subject != "" {
  raw-subject
} else if role != "" {
  "Application for " + role
} else {
  ""
}

#if date-str != "" or company != "" or subject != "" [
  #block(below: cfg.block_gap * 1.15)[
    #set text(font: sans-font, size: cfg.meta_size, fill: ink)
    #set par(leading: 0.50em, spacing: cfg.meta_gap)
    #if date-str != "" [
      #block(below: cfg.meta_gap)[#breakable-text(date-str)]
    ]
    #if company != "" [
      #block(below: cfg.meta_gap)[#strong(breakable-text(company))]
    ]
    #if subject != "" [
      #block(below: 0pt)[#breakable-text(subject)]
    ]
  ]
]

// --- Optional Salutation (omitted cleanly when empty, matching Rystad direct-open) ---
#let salutation = safe-str(data.at("salutation", default: ""))
#if salutation != "" [
  #block(below: cfg.par_spacing)[#breakable-text(smart-quotes(salutation))]
]

// --- Body Paragraphs (Classic Book Serif) ---
#let paragraphs = data.at("paragraphs", default: ()).map(p => str(p).trim()).filter(non-empty)
// Keep a visible gap beyond normal line leading, even when the previous
// paragraph ends on a full line. Avoid adding extra space at page breaks.
#for para in paragraphs {
  block(above: cfg.leading + cfg.par_spacing, below: 0pt, breakable: true)[
    #breakable-text(smart-quotes(para))
  ]
}

// --- Sign-off & Signature (Deduplicated, Regular Weight Rystad Style) ---
#let sig-name = safe-str(data.at("signature_name", default: ""))
#let final-sig = if sig-name != "" { sig-name } else { candidate-name }
#let sign-off = dedupe-sign-off(data.at("sign_off", default: ""), final-sig, candidate-name)

#if sign-off != "" or final-sig != "" [
  #block(above: cfg.leading + cfg.par_spacing, breakable: true)[
    #if sign-off != "" [
      #breakable-text(sign-off)
      #v(cfg.sig_gap)
    ]
    #if final-sig != "" [
      #breakable-text(final-sig)
    ]
  ]
]
