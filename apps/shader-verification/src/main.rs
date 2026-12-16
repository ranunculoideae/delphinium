//! `shader-verification <shader archive> [program key...]`: the title's programs (or those
//! of the keys given) that run in play as
//! hand-written replacements (`shaders/replace`), and those whose translation traces host
//! ray queries in place of the title's walk, each run on the console reference and on the
//! host as it runs in play, every buffer compared (`shader_diff::diff`). A table of the
//! verdicts, and exit code 1 if a host's result differs from the reference's or a host run
//! fails or does not finish.
//!
//! The host shader is the packaged replacement or the translation. The verifier calls
//! `d3d12x::shader_replace::apply` with the translated interface or, when translation
//! fails, the layout from the program and its `.interface` file. It reads replacements
//! beside the executable or from `target\shader-replace` in the build tree.
//! Where it traces host structures, every structure view shows the one scene
//! ([`shader_verification`]): the console's structures in the view's buffer of the world,
//! the top level at its start, and the host's bound in their place. Shadow light records
//! with a per-light structure selector run twice, first with zero for the fixed view,
//! then with the structure bound at a nonzero heap slot. The heap row counts scene
//! dependence only in worlds that read that descriptor. The five passes with heap selectors
//! also run seeds 1–4 with two adjacent tiles of an enabled light, reported as
//! 20001–20004. Checkerboard uses its own two-word tiles for seeds 20001–20008.
//! Mixed and Shared add up to twelve pixel lists with tagged normals, seeds 21001–21072.
//! The ordinary worlds are the
//! first four in which the reference's walks test a node, if any, and copies of them with
//! dwords the reference read in them drawn anew, each kept if it takes more of the program
//! (a fuzz, guided by what the reference runs); where the reference's results do not
//! depend on the scene, it is scaled and moved onto one of the rays, the placements that
//! most rays meet first, if that makes them.
//!
//! Each program runs in a child process on WARP, and then on the card; on the card alone
//! when the adapters coincide, WARP is unavailable, or WARP cannot run its waves. The host
//! runs only the worlds the reference finished, the card none of a program the reference
//! ran to its step budget. A child is stopped after `HOST_TIMEOUT` without host progress.
//! Each completed scene dispatch renews that deadline. A card timeout, fault or
//! removal ends the run.
//!
//! What the worlds take of the program (`shader_diff::fuzz::coverage`): of its instructions,
//! those the reference ran with a lane on; of its conditional branches, those it took both
//! ways; of its stores, those that wrote within their memory. Under half of any, an equal
//! verdict is "weak" by that measure. Scene coverage counts compared reference dwords
//! that change when the scene moves out of reach. Zero means that even an equal verdict
//! says nothing about the walks. The
//! rays: those the reference's walks test against a top level's nodes, distinct, traced
//! through the scene by brute force (no mask, no flag, no culling): how many meet it, miss
//! it, or are NaN or off the node test's scale (a direction whose reciprocal flushes to 0);
//! how many meet two triangles or more, a non-opaque one, a back face; the instances met
//! (each has its own mask and flags); and how many pass within `scene::NEAR` of an edge or
//! meet two triangles at about one distance, where either answer is right. Of a world with
//! a ray off scale, the results that hang on the scene may take any value.

mod driver;

fn main() -> std::process::ExitCode {
    driver::main()
}
