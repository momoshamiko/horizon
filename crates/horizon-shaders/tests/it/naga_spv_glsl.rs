//! Check the instructions a Vulkan driver gets for GLSL shader pack constructs.

use horizon_shaders::parse_glsl;
use naga::back::spv;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use spirv::Op;

fn fragment(source: &str) -> Vec<u32> {
    let source = format!("#version 450\nlayout(location=0) out float color;\n{source}");
    let stage = naga::ShaderStage::Fragment;
    let module = parse_glsl(&stage.into(), &source).unwrap();
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap();
    let pipeline = spv::PipelineOptions {
        shader_stage: stage,
        entry_point: "main".into(),
    };
    spv::write_vec(&module, &info, &Default::default(), Some(&pipeline)).unwrap()
}

fn instructions(words: &[u32]) -> impl Iterator<Item = (Op, &[u32])> {
    // Skip the five-word module header. Each instruction starts with word count | opcode.
    let mut remaining = &words[5..];
    std::iter::from_fn(move || {
        let header = *remaining.first()?;
        let (instruction, rest) = remaining.split_at((header >> 16) as usize);
        remaining = rest;
        Some((Op::from_u32(header & 0xffff).unwrap(), &instruction[1..]))
    })
}

#[test]
fn float_inequality_includes_nan() {
    let words = fragment(
        "layout(location=0) in float x;
         void main() { color = x != x ? 1.0 : 0.0; }",
    );
    assert!(instructions(&words).any(|(op, _)| op == Op::FUnordNotEqual));
}

#[test]
fn image_atomic_returns_the_value_from_the_update() {
    let words = fragment(
        "layout(binding=0, r32ui) uniform uimage2D img;
         void main() { color = float(imageAtomicAdd(img, ivec2(0), 1u)); }",
    );
    let (_, add) = instructions(&words)
        .find(|(op, _)| *op == Op::AtomicIAdd)
        .unwrap();
    let (_, convert) = instructions(&words)
        .find(|(op, _)| *op == Op::ConvertUToF)
        .unwrap();
    assert_eq!(
        convert[2], add[1],
        "the conversion must consume the atomic result"
    );
    assert!(!instructions(&words).any(|(op, _)| op == Op::ImageRead));
}

#[test]
fn shared_switch_body_falls_through_to_the_next_case() {
    let words = fragment(
        "layout(location=0) flat in int selector;
         void main() {
             color = 0.0;
             switch (selector) {
                 case 0:
                 case 1: color = 1.0;
                 case 2: color += 2.0; break;
                 default: color = -1.0;
             }
         }",
    );
    let mut code = instructions(&words);
    let (_, switch) = code.find(|(op, _)| *op == Op::Switch).unwrap();
    let target = |value| {
        switch[2..]
            .chunks_exact(2)
            .find(|pair| pair[0] == value)
            .unwrap()[1]
    };
    let shared = target(0);
    assert_eq!(shared, target(1));
    assert_ne!(shared, target(2));
    code.find(|(op, args)| *op == Op::Label && args[0] == shared)
        .unwrap();
    let (_, branch) = code.find(|(op, _)| *op == Op::Branch).unwrap();
    assert_eq!(branch[0], target(2));
}
