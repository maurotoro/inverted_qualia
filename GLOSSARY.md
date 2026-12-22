# Inverted Qualia

A computational take on the [inverted qualia thought experiment](https://plato.stanford.edu/entries/qualia-inverted/): we model **Observers** that learn to name the colors of their **Qualia spaces** with fixed, shared labels, apply **Inversions** to those spaces, and test whether the inversion leaves a trace in the naming.

## Language

### The thought experiment

**Qualia**:
The subjective, internal experience of a color — personal, ineffable, not directly observable. We access it only through behavior.

**Inverted qualia**:
The thought experiment that two physically identical **Observers** can have opposite **Qualia** while behaving identically.
_Avoid_: inverted spectrum

**Undetectability**:
The property of an **Inversion** that leaves no measurable trace in an **Observer's** naming: test-accuracy parity with the plain Observer, and naming agreement at the plain-twin noise floor. The central question of the project.

### The modelled observer

**Observer**:
The modelled subject: an agent that learns to assign **Color families** to the colors of its **Qualia space** -- a **Categorizer** over the perception space (CIELAB), trained on its own spectrum -- and can name new colors. One observer has exactly one Qualia space.
_Avoid_: perceiver, subject

**Categorizer**:
The learned naming model of an **Observer**: a supervised mapping from the Observer's perception-space (CIELAB) coordinates to **Color families**. The implemented kinds: LDA and an MLP, plus a k-means clustering variant kept for comparison.

**Learned categorization**:
The modeling stance that naming a color is applying a learned mapping from experienced coordinates to **Color families**; the mapping is trained on the Observer's own spectrum against the fixed, shared labels.
_Avoid_: perception as discrimination

**Consistency**:
The agreement of an **Observer's** naming across repeated trainings of the same task.

### Colors and spaces

**Color space**:
A coordinate system for colors. This project uses three: **RGB**, **HSV**, and **CIELAB** — with fixed roles: the **Inversions** are expressed on HSV (the manipulation space), the Observer's discrimination and learning happen in CIELAB (the perception space), and RGB is the datasets' storage format.

**Qualia space**:
Colors as an **Observer** experiences them: a **Color space** after that observer's **Inversion** has been applied.

**Inversion**:
A transformation of a **Qualia space** modelling an inverted-experience scenario: reflecting one HSV channel (hue, saturation, or value), rotating the hue wheel (a **hue shift** — half a turn maps every hue to its complement), reassigning hues, or scrambling the experienced colors — globally (the control: it destroys the coordinate-to-label pairing) or within each **Color family** (it preserves the pairing over the whole dataset). See `docs/adr/0002-supervised-categorization.md`.

**Color name**:
An empirically collected color label from the XKCD color survey (e.g. "cloudy blue"), paired with an RGB value.

**Color family**:
The label an **Observer** learns to assign to colors. The rgb dataset uses the nine basic color terms — blue, brown, green, grey, orange, pink, purple, red, yellow — while the satfaces dataset uses its raw **Color names** as families (22 of them, e.g. "dark blue", "teal").
_Avoid_: class, category

**Light family**:
One of the lightness modifiers found in **Color names** — bright, dark, light, pale.

**Prototype**:
The representative color of a **Color family**, used for description and plots; it plays no role in naming. For the rgb dataset it is the color whose name equals the family; for the satfaces dataset, the per-family median.
_Avoid_: centroid, exemplar

### Data

**rgb dataset**:
The XKCD color survey's color name → RGB mapping, one row per **Color name**.

**satfaces dataset**:
RGB samples taken along the saturation faces of the RGB cube, labeled by color name — many samples per **Color family**.
