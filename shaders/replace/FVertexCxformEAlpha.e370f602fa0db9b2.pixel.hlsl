// FVertexCxformEAlpha e370f602fa0db9b2, pixel: a colour transform of the vertex colour, no textures.
// rgba = saturate(COLOR0 * TEXCOORD1 + TEXCOORD0) (the console's v_fmac_f32 then v_med3_f32 x, 0, 1);
// alpha is then multiplied by COLOR1.w (the console's v_mul_legacy_f32: 0 times anything, an infinity or a
// NaN included, is +0). The console packs the output to f16 rounding toward zero; the 32-bit value goes to the
// output merger here, as the translation's does.
//
// Interface: none (no user data, views or samplers). Signature (the translation's): COLOR0 (register 0,
// xyzw), COLOR1 (1, w read), TEXCOORD0 (2), TEXCOORD1 (3), all linear float4; SV_Target0.
// saturate is med3(x, 0, 1) for every x, a NaN included (0); only the sign of a zero may differ.

float4 main(float4 c0 : COLOR0, float4 c1 : COLOR1, float4 t0 : TEXCOORD0, float4 t1 : TEXCOORD1) : SV_Target0
{
    precise float4 o = saturate(mad(c0, t1, t0));
    o.a = min(abs(o.a), abs(c1.w)) == 0.0f ? 0.0f : o.a * c1.w;
    return o;
}
