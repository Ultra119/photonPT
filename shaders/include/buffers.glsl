/*
(included by final.fsh)

Keep all color attachments within 0..15 for Iris 1.8 compatibility.

const int colortex0Format  = R11F_G11F_B10F; // full res    | vanilla sun and moon (skytextured -> d4), scene color (d4 -> c4), bloom tiles (c5 -> c14), final color (c19 -> final)
const int colortex1Format  = RGBA16;         // full res    | gbuffer data 0 (albedo, material_mask + entity tag, flat normal, light), LoD water data (translucent -> c1)
const int colortex2Format  = RGBA16;         // full res    | gbuffer data 1 (solid -> d4), optical glass filter (translucent -> c4)
const int colortex3Format  = RGBA8;          // full res    | OF damage overlay/enchantment glint (solid -> d4), refraction data (translucent -> c1), bloomy fog amount (c1 -> c14)
const int colortex4Format  = RGBA16F;        // 192x108     | sky map + light colors/sky SH (d0 -> c1)
const int colortex5Format  = RGBA16F;        // full res    | scene history (always)
const int colortex6Format  = RGBA16;         // half res    | contact AO and receiver guide (d3 -> d4)
const int colortex7Format  = RGBA16F;        // full res | Movie bokeh splat (c2), lens flare (c5->c19); cloud override in prepare/deferred
const int colortex8Format  = RGBA16;         // 512x512     | solar transmission, blocker height, coverage, growth
const int colortex9Format  = RGBA16F;        // clouds res  | low-res clouds (d1 -> d2)
const int colortex10Format = RG16F;          // clouds res  | low-res clouds apparent distance and indirect scattering (d1 -> d2)
const int colortex11Format = RGBA16F;        // full res    | clouds history (always)
const int colortex12Format = RGB16F;         // full res    | clouds pixel age, apparent distance, indirect scattering (always)
const int colortex13Format = RGBA16F;        // full res    | rendered translucent layer (translucent -> c1)
const int colortex14Format = RG16F;          // half res    | reversed depth for clouds and contact AO age (d3 history)
const int colortex15Format = RG32F;          // full res    | R: LoD combined depth (d2 -> c4), G: resolved TAA depth and class (c4 history)

const bool colortex0Clear  = true;
const bool colortex1Clear  = false;
*/
#ifdef VOXY
/*
const bool colortex2Clear  = true;
const vec4 colortex2ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
*/
#else
/*
const bool colortex2Clear  = false;
*/
#endif
/*
const bool colortex3Clear  = true;
const bool colortex4Clear  = false;
const bool colortex5Clear  = false;
const bool colortex6Clear  = false;
const bool colortex7Clear  = true;
const bool colortex8Clear  = false;
const bool colortex9Clear  = false;
const bool colortex10Clear = false;
const bool colortex11Clear = false;
const bool colortex12Clear = false;
const bool colortex13Clear = true;
const bool colortex14Clear = false;
const bool colortex15Clear = false;

const vec4 colortex0ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const vec4 colortex3ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const vec4 colortex7ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const vec4 colortex13ClearColor = vec4(0.0, 0.0, 0.0, 0.0);
const vec4 shadowcolor0ClearColor = vec4(0.0, 0.0, 0.0, 0.0);

*/
