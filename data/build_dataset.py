"""
Builds the labeled dataset for the Product Attribute Extraction assignment.

Each record:
{
  "id": int,
  "text": "<product description>",
  "labels": {
      "silhouette": [...],
      "fabric": [...],
      "neckline": [...],
      "sleeve": [...],
      "length": [...],
      "embellishment": [...],
      "color": [...],
      "category": [...]
  }
}

Every attribute is a LIST (multi-label), since a single description can carry
more than one value for an attribute (e.g. two colors, or "pleated + beaded").
An empty list means the attribute is not mentioned in the text (not every
description mentions every attribute -- this mirrors real catalog data).
"""
import json

records = [
("Floor length chiffon bridesmaid dress with pleated bodice and V neckline available in sage and dusty blue",
 {"silhouette": [], "fabric": ["chiffon"], "neckline": ["v neckline"], "sleeve": [], "length": ["floor length"],
  "embellishment": ["pleated"], "color": ["sage", "dusty blue"], "category": ["bridesmaid dress"]}),

("Sparkly sequin fitted prom gown featuring a deep illusion neckline and open back",
 {"silhouette": ["fitted"], "fabric": ["sequin"], "neckline": ["illusion neckline"], "sleeve": [], "length": [],
  "embellishment": ["sparkly", "open back"], "color": [], "category": ["prom gown"]}),

("Off shoulder satin ball gown with corset bodice and sweep train in royal navy",
 {"silhouette": ["ball gown"], "fabric": ["satin"], "neckline": ["off shoulder"], "sleeve": [], "length": ["sweep train"],
  "embellishment": ["corset"], "color": ["royal navy"], "category": ["gown"]}),

("Lace mermaid wedding dress with long sleeves and scalloped hem",
 {"silhouette": ["mermaid"], "fabric": ["lace"], "neckline": [], "sleeve": ["long sleeves"], "length": [],
  "embellishment": ["scalloped hem"], "color": [], "category": ["wedding dress"]}),

("Short cocktail dress with feather trim and beaded waist detail",
 {"silhouette": [], "fabric": [], "neckline": [], "sleeve": [], "length": ["short"],
  "embellishment": ["feather trim", "beaded"], "color": [], "category": ["cocktail dress"]}),

("Tulle A line evening gown with floral embroidery and cap sleeves",
 {"silhouette": ["a-line"], "fabric": ["tulle"], "neckline": [], "sleeve": ["cap sleeves"], "length": [],
  "embellishment": ["embroidery"], "color": [], "category": ["evening gown"]}),

("Stretch jersey sheath dress with ruched waist and side slit",
 {"silhouette": ["sheath"], "fabric": ["jersey"], "neckline": [], "sleeve": [], "length": ["side slit"],
  "embellishment": ["ruched"], "color": [], "category": ["dress"]}),

("Strapless sweetheart neckline glitter gown with layered skirt",
 {"silhouette": [], "fabric": ["glitter"], "neckline": ["sweetheart"], "sleeve": ["strapless"], "length": [],
  "embellishment": ["layered"], "color": [], "category": ["gown"]}),

("One shoulder draped chiffon dress with high slit and empire waist",
 {"silhouette": ["empire"], "fabric": ["chiffon"], "neckline": ["one shoulder"], "sleeve": [], "length": ["high slit"],
  "embellishment": ["draped"], "color": [], "category": ["dress"]}),

("Velvet winter formal dress with square neckline and puff sleeves",
 {"silhouette": [], "fabric": ["velvet"], "neckline": ["square neckline"], "sleeve": ["puff sleeves"], "length": [],
  "embellishment": [], "color": [], "category": ["formal dress"]}),

("Satin A line bridal gown with sweetheart neckline and chapel train in ivory",
 {"silhouette": ["a-line"], "fabric": ["satin"], "neckline": ["sweetheart"], "sleeve": [], "length": ["chapel train"],
  "embellishment": [], "color": ["ivory"], "category": ["wedding dress"]}),

("Sequin fitted cocktail dress with halter neckline and thigh high slit",
 {"silhouette": ["fitted"], "fabric": ["sequin"], "neckline": ["halter"], "sleeve": [], "length": ["high slit"],
  "embellishment": [], "color": [], "category": ["cocktail dress"]}),

("Chiffon empire waist bridesmaid dress with cap sleeves in blush pink",
 {"silhouette": ["empire"], "fabric": ["chiffon"], "neckline": [], "sleeve": ["cap sleeves"], "length": [],
  "embellishment": [], "color": ["blush pink"], "category": ["bridesmaid dress"]}),

("Lace fit and flare cocktail dress with boat neck and three quarter sleeves",
 {"silhouette": ["fit-and-flare"], "fabric": ["lace"], "neckline": ["boat neck"], "sleeve": ["three quarter sleeves"], "length": [],
  "embellishment": [], "color": [], "category": ["cocktail dress"]}),

("Beaded mermaid evening gown with illusion sleeves and sweep train in emerald",
 {"silhouette": ["mermaid"], "fabric": [], "neckline": [], "sleeve": ["illusion sleeves"], "length": ["sweep train"],
  "embellishment": ["beaded"], "color": ["emerald"], "category": ["evening gown"]}),

("Tulle ball gown quinceanera dress with off shoulder neckline and floral appliques",
 {"silhouette": ["ball gown"], "fabric": ["tulle"], "neckline": ["off shoulder"], "sleeve": [], "length": [],
  "embellishment": ["appliques"], "color": [], "category": ["quinceanera dress"]}),

("Satin slip dress with cowl neck and side slit in champagne",
 {"silhouette": ["slip"], "fabric": ["satin"], "neckline": ["cowl neck"], "sleeve": [], "length": ["side slit"],
  "embellishment": [], "color": ["champagne"], "category": ["dress"]}),

("Sequin mini dress with long sleeves and high neck for a New Year party",
 {"silhouette": [], "fabric": ["sequin"], "neckline": ["high neck"], "sleeve": ["long sleeves"], "length": ["mini"],
  "embellishment": [], "color": [], "category": ["party dress"]}),

("Chiffon maxi dress with V neckline and flutter sleeves in coral",
 {"silhouette": [], "fabric": ["chiffon"], "neckline": ["v neckline"], "sleeve": ["flutter sleeves"], "length": ["maxi"],
  "embellishment": [], "color": ["coral"], "category": ["dress"]}),

("Velvet wrap dress with deep V neckline and long sleeves in wine red",
 {"silhouette": ["wrap"], "fabric": ["velvet"], "neckline": ["v neckline"], "sleeve": ["long sleeves"], "length": [],
  "embellishment": [], "color": ["wine red"], "category": ["dress"]}),

("Organza ball gown with sweetheart neckline and beaded bodice in gold",
 {"silhouette": ["ball gown"], "fabric": ["organza"], "neckline": ["sweetheart"], "sleeve": [], "length": [],
  "embellishment": ["beaded"], "color": ["gold"], "category": ["gown"]}),

("Sheath midi dress with square neckline and cap sleeves in black",
 {"silhouette": ["sheath"], "fabric": [], "neckline": ["square neckline"], "sleeve": ["cap sleeves"], "length": ["midi"],
  "embellishment": [], "color": ["black"], "category": ["dress"]}),

("Lace wedding gown with illusion neckline and long sleeves and cathedral train",
 {"silhouette": [], "fabric": ["lace"], "neckline": ["illusion neckline"], "sleeve": ["long sleeves"], "length": ["cathedral train"],
  "embellishment": [], "color": [], "category": ["wedding dress"]}),

("Satin fit and flare prom dress with one shoulder neckline in burgundy",
 {"silhouette": ["fit-and-flare"], "fabric": ["satin"], "neckline": ["one shoulder"], "sleeve": [], "length": [],
  "embellishment": [], "color": ["burgundy"], "category": ["prom gown"]}),

("Chiffon A line bridesmaid gown with pleated skirt and halter neckline in lavender",
 {"silhouette": ["a-line"], "fabric": ["chiffon"], "neckline": ["halter"], "sleeve": [], "length": [],
  "embellishment": ["pleated"], "color": ["lavender"], "category": ["bridesmaid dress"]}),

("Glitter mermaid prom gown with off shoulder sleeves and side slit in silver",
 {"silhouette": ["mermaid"], "fabric": ["glitter"], "neckline": [], "sleeve": ["off shoulder sleeves"], "length": ["side slit"],
  "embellishment": [], "color": ["silver"], "category": ["prom gown"]}),

("Tulle princess ball gown with corset bodice and beaded appliques in white",
 {"silhouette": ["ball gown"], "fabric": ["tulle"], "neckline": [], "sleeve": [], "length": [],
  "embellishment": ["corset", "beaded", "appliques"], "color": ["white"], "category": ["wedding dress"]}),

("Jersey wrap dress with V neckline and short sleeves in navy",
 {"silhouette": ["wrap"], "fabric": ["jersey"], "neckline": ["v neckline"], "sleeve": ["short sleeves"], "length": [],
  "embellishment": [], "color": ["navy"], "category": ["dress"]}),

("Sequin sheath cocktail dress with halter neckline and open back in black",
 {"silhouette": ["sheath"], "fabric": ["sequin"], "neckline": ["halter"], "sleeve": [], "length": [],
  "embellishment": ["open back"], "color": ["black"], "category": ["cocktail dress"]}),

("Chiffon empire waist maternity gown with cap sleeves and floor length hem in dusty rose",
 {"silhouette": ["empire"], "fabric": ["chiffon"], "neckline": [], "sleeve": ["cap sleeves"], "length": ["floor length"],
  "embellishment": [], "color": ["dusty rose"], "category": ["maternity dress"]}),

("Satin ball gown with off shoulder neckline and sweep train in champagne gold",
 {"silhouette": ["ball gown"], "fabric": ["satin"], "neckline": ["off shoulder"], "sleeve": [], "length": ["sweep train"],
  "embellishment": [], "color": ["champagne gold"], "category": ["wedding dress"]}),

("Lace sheath dress with illusion neckline and three quarter sleeves in nude",
 {"silhouette": ["sheath"], "fabric": ["lace"], "neckline": ["illusion neckline"], "sleeve": ["three quarter sleeves"], "length": [],
  "embellishment": [], "color": ["nude"], "category": ["dress"]}),

("Velvet A line gown with square neckline and puff sleeves in forest green",
 {"silhouette": ["a-line"], "fabric": ["velvet"], "neckline": ["square neckline"], "sleeve": ["puff sleeves"], "length": [],
  "embellishment": [], "color": ["forest green"], "category": ["gown"]}),

("Tulle fit and flare quinceanera dress with beaded bodice and cap sleeves in pink",
 {"silhouette": ["fit-and-flare"], "fabric": ["tulle"], "neckline": [], "sleeve": ["cap sleeves"], "length": [],
  "embellishment": ["beaded"], "color": ["pink"], "category": ["quinceanera dress"]}),

("Chiffon high low dress with V neckline and flutter sleeves in turquoise",
 {"silhouette": [], "fabric": ["chiffon"], "neckline": ["v neckline"], "sleeve": ["flutter sleeves"], "length": ["high low"],
  "embellishment": [], "color": ["turquoise"], "category": ["dress"]}),

("Satin mermaid prom gown with sweetheart neckline and lace up back in red",
 {"silhouette": ["mermaid"], "fabric": ["satin"], "neckline": ["sweetheart"], "sleeve": [], "length": [],
  "embellishment": ["lace up back"], "color": ["red"], "category": ["prom gown"]}),

("Sequin mini dress with one shoulder neckline and long sleeves in copper",
 {"silhouette": [], "fabric": ["sequin"], "neckline": ["one shoulder"], "sleeve": ["long sleeves"], "length": ["mini"],
  "embellishment": [], "color": ["copper"], "category": ["party dress"]}),

("Lace ball gown wedding dress with illusion sleeves and beaded lace bodice",
 {"silhouette": ["ball gown"], "fabric": ["lace"], "neckline": [], "sleeve": ["illusion sleeves"], "length": [],
  "embellishment": ["beaded"], "color": [], "category": ["wedding dress"]}),

("Chiffon sheath dress with halter neckline and side slit in cobalt blue",
 {"silhouette": ["sheath"], "fabric": ["chiffon"], "neckline": ["halter"], "sleeve": [], "length": ["side slit"],
  "embellishment": [], "color": ["cobalt blue"], "category": ["dress"]}),

("Velvet fit and flare cocktail dress with off shoulder sleeves in maroon",
 {"silhouette": ["fit-and-flare"], "fabric": ["velvet"], "neckline": [], "sleeve": ["off shoulder sleeves"], "length": [],
  "embellishment": [], "color": ["maroon"], "category": ["cocktail dress"]}),

("Tulle A line prom gown with corset bodice and cap sleeves in periwinkle",
 {"silhouette": ["a-line"], "fabric": ["tulle"], "neckline": [], "sleeve": ["cap sleeves"], "length": [],
  "embellishment": ["corset"], "color": ["periwinkle"], "category": ["prom gown"]}),

("Satin wrap dress with V neckline and three quarter sleeves in teal",
 {"silhouette": ["wrap"], "fabric": ["satin"], "neckline": ["v neckline"], "sleeve": ["three quarter sleeves"], "length": [],
  "embellishment": [], "color": ["teal"], "category": ["dress"]}),

("Lace mermaid gown with off shoulder neckline and chapel train in champagne",
 {"silhouette": ["mermaid"], "fabric": ["lace"], "neckline": ["off shoulder"], "sleeve": [], "length": ["chapel train"],
  "embellishment": [], "color": ["champagne"], "category": ["wedding dress"]}),

("Glitter fitted cocktail dress with sweetheart neckline and open back in black",
 {"silhouette": ["fitted"], "fabric": ["glitter"], "neckline": ["sweetheart"], "sleeve": [], "length": [],
  "embellishment": ["open back"], "color": ["black"], "category": ["cocktail dress"]}),

("Chiffon empire waist gown with illusion neckline and cap sleeves in sage green",
 {"silhouette": ["empire"], "fabric": ["chiffon"], "neckline": ["illusion neckline"], "sleeve": ["cap sleeves"], "length": [],
  "embellishment": [], "color": ["sage green"], "category": ["gown"]}),

("Satin ball gown quinceanera dress with beaded bodice and off shoulder sleeves in blush",
 {"silhouette": ["ball gown"], "fabric": ["satin"], "neckline": [], "sleeve": ["off shoulder sleeves"], "length": [],
  "embellishment": ["beaded"], "color": ["blush"], "category": ["quinceanera dress"]}),

("Jersey sheath dress with square neckline and cap sleeves in charcoal",
 {"silhouette": ["sheath"], "fabric": ["jersey"], "neckline": ["square neckline"], "sleeve": ["cap sleeves"], "length": [],
  "embellishment": [], "color": ["charcoal"], "category": ["dress"]}),

("Tulle mermaid prom gown with sweetheart neckline and side slit in ruby red",
 {"silhouette": ["mermaid"], "fabric": ["tulle"], "neckline": ["sweetheart"], "sleeve": [], "length": ["side slit"],
  "embellishment": [], "color": ["ruby red"], "category": ["prom gown"]}),

("Velvet sheath cocktail dress with V neckline and long sleeves in plum",
 {"silhouette": ["sheath"], "fabric": ["velvet"], "neckline": ["v neckline"], "sleeve": ["long sleeves"], "length": [],
  "embellishment": [], "color": ["plum"], "category": ["cocktail dress"]}),

("Lace A line wedding dress with high neck and long sleeves and chapel train",
 {"silhouette": ["a-line"], "fabric": ["lace"], "neckline": ["high neck"], "sleeve": ["long sleeves"], "length": ["chapel train"],
  "embellishment": [], "color": [], "category": ["wedding dress"]}),

("Sequin ball gown with off shoulder neckline and beaded skirt in rose gold",
 {"silhouette": ["ball gown"], "fabric": ["sequin"], "neckline": ["off shoulder"], "sleeve": [], "length": [],
  "embellishment": ["beaded"], "color": ["rose gold"], "category": ["gown"]}),

("Chiffon fit and flare bridesmaid dress with halter neckline in dusty blue",
 {"silhouette": ["fit-and-flare"], "fabric": ["chiffon"], "neckline": ["halter"], "sleeve": [], "length": [],
  "embellishment": [], "color": ["dusty blue"], "category": ["bridesmaid dress"]}),

("Satin sheath prom dress with one shoulder sleeve and thigh high slit in emerald green",
 {"silhouette": ["sheath"], "fabric": ["satin"], "neckline": [], "sleeve": ["one shoulder sleeve"], "length": ["high slit"],
  "embellishment": [], "color": ["emerald green"], "category": ["prom gown"]}),

("Tulle ball gown with illusion neckline and beaded bodice in ivory white",
 {"silhouette": ["ball gown"], "fabric": ["tulle"], "neckline": ["illusion neckline"], "sleeve": [], "length": [],
  "embellishment": ["beaded"], "color": ["ivory white"], "category": ["wedding dress"]}),

("Velvet wrap gown with deep V neckline and long sleeves in emerald",
 {"silhouette": ["wrap"], "fabric": ["velvet"], "neckline": ["v neckline"], "sleeve": ["long sleeves"], "length": [],
  "embellishment": [], "color": ["emerald"], "category": ["gown"]}),

("Chiffon A line evening gown with cap sleeves and floral embroidery in coral pink",
 {"silhouette": ["a-line"], "fabric": ["chiffon"], "neckline": [], "sleeve": ["cap sleeves"], "length": [],
  "embellishment": ["embroidery"], "color": ["coral pink"], "category": ["evening gown"]}),

("Satin fitted cocktail dress with sweetheart neckline and side slit in black",
 {"silhouette": ["fitted"], "fabric": ["satin"], "neckline": ["sweetheart"], "sleeve": [], "length": ["side slit"],
  "embellishment": [], "color": ["black"], "category": ["cocktail dress"]}),

("Lace fit and flare prom dress with illusion sleeves and beaded waistline in champagne",
 {"silhouette": ["fit-and-flare"], "fabric": ["lace"], "neckline": [], "sleeve": ["illusion sleeves"], "length": [],
  "embellishment": ["beaded"], "color": ["champagne"], "category": ["prom gown"]}),

("Glitter mermaid gown with off shoulder neckline and sweep train in gold",
 {"silhouette": ["mermaid"], "fabric": ["glitter"], "neckline": ["off shoulder"], "sleeve": [], "length": ["sweep train"],
  "embellishment": [], "color": ["gold"], "category": ["gown"]}),

("Chiffon maxi dress with halter neckline and side slit in mustard yellow",
 {"silhouette": [], "fabric": ["chiffon"], "neckline": ["halter"], "sleeve": [], "length": ["maxi", "side slit"],
  "embellishment": [], "color": ["mustard yellow"], "category": ["dress"]}),

("Satin A line quinceanera gown with sweetheart neckline and beaded bodice in blush pink",
 {"silhouette": ["a-line"], "fabric": ["satin"], "neckline": ["sweetheart"], "sleeve": [], "length": [],
  "embellishment": ["beaded"], "color": ["blush pink"], "category": ["quinceanera dress"]}),
]

data = []
for i, (text, labels) in enumerate(records, start=1):
    data.append({"id": i, "text": text, "labels": labels})

with open("dataset.json", "w") as f:
    json.dump(data, f, indent=2)

print(f"Wrote {len(data)} labeled records to dataset.json")
