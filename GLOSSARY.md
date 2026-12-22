# Inverted Qualia

A computational take on the [inverted qualia thought experiment](https://plato.stanford.edu/entries/qualia-inverted/): we model **Observers** that name colors by discriminating clusters in **Color spaces**, apply **Inversions** to their **Qualia spaces**, and test whether the inversion is detectable from behavior alone.

## Language

### The thought experiment

**Qualia**:
The subjective, internal experience of a color — personal, ineffable, not directly observable. We access it only through behavior.

**Inverted qualia**:
The thought experiment that two physically identical **Observers** can have opposite **Qualia** while behaving identically.
_Avoid_: inverted spectrum

**Undetectability**:
The property of an **Inversion** whose effects cannot be recovered from an **Observer's** naming behavior. The central question of the project.

### The modelled observer

**Observer**:
The modelled subject: an agent that discriminates colors into **Color families** and can name new colors. One observer has exactly one **Qualia space**.
_Avoid_: perceiver, subject

**Perception as discrimination**:
The modeling stance that perceiving is consistently grouping similar colors under one label; operationalized as clustering within each **Color space**.

**Consistency**:
The agreement of an **Observer's** clusterings across repeated runs of the same task.

### Colors and spaces

**Color space**:
A coordinate system for colors. This project uses three: **RGB**, **HSV**, and **CIELAB**.

**Qualia space**:
Colors as an **Observer** experiences them: a **Color space** after that observer's **Inversion** has been applied.

**Inversion**:
A transformation of a **Qualia space** modelling an inverted-experience scenario: reflecting one HSV channel (hue, saturation, or value) or scrambling the experienced colors — globally (the detection control, kept anchored to the plain Prototypes) or within each **Color family** (the undetectability candidate). See `docs/adr/0001-inversion-semantics-and-label-policy.md`.

**Color name**:
An empirically collected color label from the XKCD color survey (e.g. "cloudy blue"), paired with an RGB value.

**Color family**:
The label an **Observer** learns to assign to colors. The rgb dataset uses the nine basic color terms — blue, brown, green, grey, orange, pink, purple, red, yellow — while the satfaces dataset uses its raw **Color names** as families (22 of them, e.g. "dark blue", "teal").
_Avoid_: class, category

**Light family**:
One of the lightness modifiers found in **Color names** — bright, dark, light, pale.

**Prototype**:
The representative color of a **Color family** used to anchor cluster labels: the color whose name equals the family (rgb dataset), or the per-family median (satfaces dataset).
_Avoid_: centroid, exemplar

### Data

**rgb dataset**:
The XKCD color survey's color name → RGB mapping, one row per **Color name**.

**satfaces dataset**:
RGB samples taken along the saturation faces of the RGB cube, labeled by color name — many samples per **Color family**.
