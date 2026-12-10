---
name: The life of a token
description: Botanical ink and ochre pencil-on-paper visual system for an interactive GPT-2 interpretability study.
colors:
  botanical-pine: "#1e5649"
  botanical-pine-deep: "#164238"
  burnt-ochre: "#c47a2c"
  prussian-ink: "#2b4c7e"
  cotton-paper: "#f2f1ec"
  cotton-panel: "#f7f6f2"
  cotton-recessed: "#e6e4dc"
  pine-charcoal: "#1b2420"
  graphite-slate: "#3e4944"
  mineral-slate: "#525c57"
  hairline-rule: "#cdd1cc"
typography:
  display:
    fontFamily: "Fraunces, Georgia, Times New Roman, serif"
    fontSize: "2.3rem"
    fontWeight: 700
    lineHeight: 1.08
    letterSpacing: "-0.015em"
  title:
    fontFamily: "Fraunces, Georgia, Times New Roman, serif"
    fontSize: "1.32rem"
    fontWeight: 700
    lineHeight: 1.22
  body:
    fontFamily: "Fraunces, Georgia, Times New Roman, serif"
    fontSize: "1.0625rem"
    fontWeight: 400
    lineHeight: 1.58
  label:
    fontFamily: "IBM Plex Mono, ui-monospace, SFMono-Regular, Menlo, monospace"
    fontSize: "0.78rem"
    fontWeight: 500
    lineHeight: 1.45
  annotation:
    fontFamily: "Caveat, cursive"
    fontSize: "1.25rem"
    fontWeight: 700
    lineHeight: 1.15
rounded:
  sm: "4px"
  md: "6px"
  pill: "999px"
spacing:
  xs: "8px"
  sm: "16px"
  md: "24px"
  lg: "36px"
  section: "84px"
components:
  button-primary:
    backgroundColor: "{colors.botanical-pine}"
    textColor: "{colors.cotton-paper}"
    rounded: "{rounded.sm}"
    padding: "8px 14px"
  button-primary-hover:
    backgroundColor: "{colors.botanical-pine-deep}"
  button-ghost:
    backgroundColor: "{colors.cotton-paper}"
    textColor: "{colors.pine-charcoal}"
    rounded: "{rounded.sm}"
    padding: "8px 14px"
  chip-preset:
    backgroundColor: "{colors.cotton-panel}"
    textColor: "{colors.pine-charcoal}"
    rounded: "{rounded.pill}"
    padding: "6px 11px"
  panel-sticky:
    backgroundColor: "{colors.cotton-panel}"
    textColor: "{colors.pine-charcoal}"
    rounded: "{rounded.md}"
    padding: "20px 22px 22px"
---

# Design System: The life of a token

## Overview

**Creative North Star: "The Botanical Scientific Plate"**

The page is built for `Read` mode: a single light paper world where hand-drawn pencil plates and live charts share one calm editorial voice. Cool cotton paper replaces warm cream, and deep botanical pine replaces terracotta so the work reads as an archival scientific monograph rather than a generic AI artifact.

**Key Characteristics:**
- Light paper surface only, required by the `multiply` pencil-hatching canvas layers.
- Poster titles lead directly without duplicate HTML headings above them.
- Data colors separate roles clearly and stay colorblind-safe on diverging scales.

## Colors

Cool mineral cotton surfaces paired with deep pine ink, Prussian blue, and warm ochre.

### Primary
- **Botanical Pine** (`{colors.botanical-pine}`): Active nav underlines, primary buttons, selected poster outlines, connector arrows, the `a` stream, and heatmap highs. Hover deepens to **Botanical Pine Deep** (`{colors.botanical-pine-deep}`).

### Secondary
- **Burnt Ochre** (`{colors.burnt-ochre}`): Keyboard `:focus-visible` rings, active MLP neuron beads, the combined `up + into + a` patching curve, hedgehog scatter highlights, and the positive end of the 768-dim residual strip.

### Tertiary
- **Prussian Ink** (`{colors.prussian-ink}`): The `verb` patching curve, single-token patching bars, the `walked` comparison oval, and the negative end of the 768-dim residual strip.

### Neutral
- **Cotton Paper** (`{colors.cotton-paper}`): Page background and poster canvas base.
- **Cotton Panel** (`{colors.cotton-panel}`): Sticky inspection panels and preset chips.
- **Cotton Recessed** (`{colors.cotton-recessed}`): Inline token chips (`␣ball`), bar tracks, and hover fills.
- **Pine Charcoal** (`{colors.pine-charcoal}`): Primary headings and body prose.
- **Graphite Slate** (`{colors.graphite-slate}`): Secondary prose and nav links.
- **Mineral Slate** (`{colors.mineral-slate}`): Monospace metadata, captions, and axis labels.
- **Hairline Rule** (`{colors.hairline-rule}`): 1px borders and internal dividers.

**The Colorblind-Safe Stream Rule.** Diverging activation values run from Prussian Ink (negative) through Cotton Paper (zero) to Burnt Ochre (positive), never red to green.

## Typography

**Display & Body Font:** Fraunces (fallback: Georgia, Times New Roman, serif)
**Label/Mono Font:** IBM Plex Mono (fallback: ui-monospace, SFMono-Regular, Menlo, monospace)
**Annotation Font:** Caveat (poster callouts, token headers, and direct chart labels)

**Character:** Editorial serif prose paired with tabular monospace numbers (`font-variant-numeric: tabular-nums`) and hand-lettered chart annotations.

### Hierarchy
- **Display** (700, `clamp(1.65rem, 3.2vw, 2.3rem)`, line-height 1.08, tracking `-0.015em`): Section headings (`h2`).
- **Title** (700, `1.32rem`, line-height 1.22): Sticky panel titles (`h3`).
- **Body** (400, `1.0625rem`, line-height 1.58): Running prose, capped at `42em` to `62ch`.
- **Label** (400 to 500, `0.72rem` to `0.82rem`, tabular numerals): Jump links, controls, table cells, and method notes.

## Layout

- **Container:** Centered `1640px` max width with `20px` horizontal padding (respecting `safe-area-inset`).
- **Two-column desktop grid (`> 980px`):** `minmax(0, 1fr) 440px` with `36px` gap for posters, Suite, and sticky right-hand panels (`top: 72px`).
- **Mobile (`<= 980px`):** Single column; poster panels become a slide-up bottom sheet (`62vh` max height) with a Close button.
- **Vertical rhythm:** `84px` between major sections (`60px` on mobile), `24px` between headings and content, `16px` inside control groups.

## Elevation & Depth

Surfaces are flat by default. Hierarchy comes from 1px `hairline-rule` borders and subtle tonal steps (`cotton-paper` to `cotton-panel` to `cotton-recessed`) rather than drop shadows. The sole shadow is the mobile bottom-sheet lift (`0 -12px 30px -12px rgba(27, 36, 32, 0.24)`).

**The Single-Border Rule.** Never combine a 1px border with a wide soft box-shadow on desktop cards or poster frames.

## Shapes

- **Small controls and buttons (`4px`):** Block buttons, part buttons, selects, and action buttons.
- **Panels and callout boxes (`6px`):** Sticky explanation panels and isolated-pair banners.
- **Preset jump chips (`999px`):** Rounded pill buttons above the 1 to 12 block selector.
- **Poster frames (`0px`):** Sharp archival paper edges inside a 1px rule.

## Components

### Buttons
- **Shape:** `4px` radius (`{rounded.sm}`), `8px 14px` padding, `0.78rem` monospace.
- **Primary:** Botanical Pine fill with Cotton Paper text; darkens to Botanical Pine Deep on hover.
- **Ghost:** Cotton Paper fill, Pine Charcoal text, 1px Hairline Rule border; border shifts to Botanical Pine on hover.
- **Focus:** `2px solid` Burnt Ochre ring with `2px` offset.

### Preset Chips
- **Style:** Pill (`999px`), Cotton Panel background, 1px Hairline Rule border, `0.76rem` monospace.
- **Selected:** Botanical Pine text and border with `rgba(30, 86, 73, 0.09)` tint.

### Sticky Explanation Panels
- **Container:** `6px` radius, Cotton Panel fill, 1px Hairline Rule border, `20px 22px 22px` padding.
- **Behavior:** Displays a crisp WebP close-up, 2 to 3 plain sentences, and a wrap-row of region buttons; connects to the outlined poster region via a hand-drawn SVG Bezier arrow whose arrowhead follows the curve tangent.

### Top Navigation
- **Style:** Sticky translucent Cotton Paper bar (`rgba(242, 241, 236, 0.94)` with `8px` blur) and 1px bottom rule. Holds the four section jump links (`1. Forward pass` to `4. Block inspector`) with a `1.5px` Botanical Pine underline on the active section.

## Do's and Don'ts

### Do:
- **Do** keep canvas rendering at integer scale `2x` minimum (`2400x3600`) so small monospace labels stay crisp.
- **Do** use `font-variant-numeric: tabular-nums` on every table, heatmap cell, and percentage readout.
- **Do** keep poster copy, panel copy, and method notes plain and direct (one idea per sentence, no em dashes).

### Don't:
- **Don't** add visible HTML headings above posters that already print their own title on canvas.
- **Don't** add eyebrow kickers above section headings or decorative shadows on flat paper frames.
- **Don't** use warm cream (`#f3ecdc`) or terracotta (`#b4473b`) accents.
