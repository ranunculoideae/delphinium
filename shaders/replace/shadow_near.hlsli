// Share one inline query between the near ray and its continuation.
// The caller consumes each result separately so a miss keeps the previous
// committed fields and the original scratch-register values.
struct NearResult
{
    bool hit;
    float t;
    float2 bary;
    bool front;
    uint count;
    uint contribution;
    uint geometry;
    uint primitive;
};

#ifdef SHADOW_NEAR_REBASE
#define SHADOW_NEAR_T(t) (bias + (t))
#else
#define SHADOW_NEAR_T(t) (t)
#endif

NearResult trace_near(ShadowCasters casters, SamplerState samplerState, float3 origin, float3 direction,
                      float tmin, float tmax, out bool continued, out NearResult second)
{
    NearResult first = (NearResult)0;
    second = (NearResult)0;
    continued = false;
    float3 start = origin;
    [loop] for (uint passIndex = 0; passIndex < 2; ++passIndex)
    {
        NearResult result = (NearResult)0;
        if ((max(tmin, 0.0f) < tmax) && !isnan(tmin) && !any(isnan(start)) && !any(isnan(direction)))
        {
            RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> rq;
#ifdef SHADOW_NEAR_REBASE
            // On Windows AMD, nonzero TMin can add an extra TMin to both hit
            // distances and suppress the continuation at 0.4. Trace the same
            // segment from zero and restore the original t for alpha and stepping.
            float bias = max(tmin, 0.0f);
            precise float3 shifted = mad(direction, bias, start);
            RayDesc ray = { shifted, 0.0f, direction, tmax - bias };
#else
            RayDesc ray = { start, max(tmin, 0.0f), direction, tmax };
#endif
            rq.TraceRayInline(scene0, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xE5u, ray);
            while (rq.Proceed())
            {
                if (result.count == 65535u)
                {
                    rq.Abort();
                    break;
                }
                ++result.count;
                if (rq.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
                    shadow_alpha_commits(casters, SHADOW_NEAR_T(rq.CandidateTriangleRayT()), rq.CandidateInstanceID(),
                        rq.CandidateInstanceContributionToHitGroupIndex(), rq.CandidateGeometryIndex(),
                        start, direction, samplerState))
                {
                    rq.CommitNonOpaqueTriangleHit();
                    break;
                }
            }
            if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
            {
                result.hit = true;
                result.t = SHADOW_NEAR_T(rq.CommittedRayT());
                result.bary = rq.CommittedTriangleBarycentrics();
                result.front = rq.CommittedTriangleFrontFace();
                result.contribution = rq.CommittedInstanceContributionToHitGroupIndex();
                result.geometry = rq.CommittedGeometryIndex();
                result.primitive = rq.CommittedPrimitiveIndex();
            }
        }
        if (passIndex != 0)
        {
            second = result;
            break;
        }
        first = result;
        if (!result.hit || result.front || !(result.t < 0.4f)) break;
        uint record = (result.geometry & 0xffffffu) + (result.contribution & 16383u);
        if ((shadow_load(casters.records, record * 116u) & (1u << 13u)) == 0u) break;
        continued = true;
        precise float stepT = 0.001f + result.t;
#if SHADOW_ALPHA_MAD
        // The lower sampling rates also use MAD for the continuation origin.
        start = mad(direction, stepT, origin);
#else
        precise float3 delta = direction * stepT;
        precise float3 nextOrigin = delta + origin;
        start = nextOrigin;
#endif
    }
    return first;
}

#undef SHADOW_NEAR_T
