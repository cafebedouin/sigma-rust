//! Five values where sigma-rust and the JVM reference (sigma-state 6.x) disagree, on a 0.30.0 candidate.
//! Claim: each W row prints sigma-rust's result; the JVM's is in the comment. A row "diverges" when the result is not
//! the JVM's. Falsifier: a row printing the JVM value. Evidence only (prints, asserts nothing); not a regression test.
//! Run from the repo root, file in ergotree-interpreter/tests/:
//!   cargo test -p ergotree-interpreter --features arbitrary --test v030_divergences -- --nocapture
#![allow(clippy::unwrap_used)]

use ergo_chain_types::ec_point::generator;
use ergotree_interpreter::eval::test_util::try_eval_out_with_version;
use ergotree_ir::bigint256::BigInt256;
use ergotree_ir::chain::context::Context;
use ergotree_ir::ergo_tree::ErgoTree;
use ergotree_ir::mir::bin_op::{ArithOp, BinOp, BinOpKind};
use ergotree_ir::mir::constant::Constant;
use ergotree_ir::mir::expr::Expr;
use ergotree_ir::mir::method_call::MethodCall;
use ergotree_ir::mir::negation::Negation;
use ergotree_ir::mir::unary_op::OneArgOpTryBuild;
use ergotree_ir::mir::value::Value;
use ergotree_ir::serialization::SigmaSerializable;
use ergotree_ir::types::sgroup_elem;
use ergotree_ir::types::snumeric;
use ergotree_ir::unsignedbigint256::UnsignedBigInt;
use sigma_test_util::force_any_val;

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

fn ev(expr: Expr, v: u8) -> String {
    format!("{:?}", try_eval_out_with_version::<Value>(&expr, &force_any_val::<Context>(), v, 3))
}

fn parse(hex: &str) -> String {
    let t = ErgoTree::sigma_parse_bytes(&unhex(hex)).unwrap();
    format!("{:?}", t.proposition().map(|_| "parsed"))
}

fn neg<T: Into<Constant>>(c: T) -> Expr {
    Negation::try_build(Expr::Const(c.into())).unwrap().into()
}

fn arith<T: Into<Constant>>(op: ArithOp, l: T, r: T) -> Expr {
    BinOp { kind: BinOpKind::Arith(op), left: Box::new(Expr::Const(l.into())), right: Box::new(Expr::Const(r.into())) }.into()
}

fn mc(c: Constant, ms: &[ergotree_ir::types::smethod::SMethod], id: u8, args: Vec<Expr>) -> Expr {
    let m = ms.iter().find(|m| m.method_id().0 == id).unwrap().clone();
    MethodCall::new(c.into(), m, args).unwrap().into()
}

#[test]
fn v030_divergences() {
    let mut diverge = 0;
    let mut row = |name: &str, jvm: &str, got: String, is_jvm: bool| {
        if !is_jvm { diverge += 1; }
        println!("{name}: JVM {jvm} | sigma-rust {got} => {}", if is_jvm { "same" } else { "DIVERGES" });
    };
    // W1 Box.getReg (v6 method id 19); JVM: parses (and gives Some(7) with R4 = 7L; not evaluated here: the test
    // context has no such register). Parse only. Control C1: id 7 parses the body.
    let w1 = parse("1b0b00dc6313a701e4e3010405");
    row("W1 Box.getReg id 19 (parse only)", "parses", w1.clone(), !w1.contains("UnknownMethodId"));
    println!("C1 id 7 (control): {}", parse("1b0b00dc6307a701e4e3010405"));
    // W2 negation of the minimum; JVM: the same minimum (wraps). Control C2: -(Byte 5) = -5.
    println!("C2 -(Byte 5) (control): {}", ev(neg(5i8), 0));
    for (n, e, want) in [
        ("Byte", neg(i8::MIN), "Ok(Byte(-128))"),
        ("Short", neg(i16::MIN), "Ok(Short(-32768))"),
        ("Int", neg(i32::MIN), "Ok(Int(-2147483648))"),
        ("Long", neg(i64::MIN), "Ok(Long(-9223372036854775808))"),
    ] {
        let r = ev(e, 3);
        row(&format!("W2 -({n} MIN)"), "the same minimum", r.clone(), r == want);
    }
    // W3 toBytes (v6); JVM: minimal bytes, BigInt 127 -> [127]. Control C3: Long 1 -> 8 bytes.
    let w3 = ev(mc(BigInt256::from(127i64).into(), &snumeric::sbigint::METHODS, snumeric::TO_BYTES_METHOD_ID.0, vec![]), 3);
    row("W3 BigInt 127 toBytes", "[127]", w3.clone(), w3.contains("CollByte([127])"));
    let w3n = ev(mc(BigInt256::from(-32768i64).into(), &snumeric::sbigint::METHODS, snumeric::TO_BYTES_METHOD_ID.0, vec![]), 3);
    row("W3 BigInt -32768 toBytes", "[-128, 0]", w3n.clone(), w3n.contains("CollByte([-128, 0])"));
    let w3u = ev(mc(UnsignedBigInt::from(127u32).into(), &snumeric::sunsignedbigint::METHODS, snumeric::TO_BYTES_METHOD_ID.0, vec![]), 3);
    row("W3 UnsignedBigInt 127 toBytes", "[127]", w3u.clone(), w3u.contains("CollByte([127])"));
    // W4 Int.MinValue / -1 and % -1; JVM: -2147483648 and 0. Control C2: 7 / 2 = 3.
    println!("C2 7 / 2 (control): {}", ev(arith(ArithOp::Divide, 7i32, 2i32), 3));
    let d = ev(arith(ArithOp::Divide, i32::MIN, -1i32), 3);
    row("W4 Int.MinValue / -1", "-2147483648", d.clone(), d.contains("-2147483648") && !d.contains("Err"));
    let m = ev(arith(ArithOp::Modulo, i32::MIN, -1i32), 3);
    row("W4 Int.MinValue % -1", "0", m.clone(), m.contains("Int(0)"));
    let dl = ev(arith(ArithOp::Divide, i64::MIN, -1i64), 3);
    row("W4 Long.MinValue / -1", "-9223372036854775808", dl.clone(), dl.contains("Long(-9223372036854775808)"));
    // W5 GroupElement.expUnsigned (v6 method id 6); JVM: the generator for exponent 1 (SANTA vector tree).
    let w5 = parse("1b2e02070279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798090101dc07067300017301");
    row("W5 GroupElement.expUnsigned", "parses; the generator", w5.clone(), !w5.contains("UnknownMethodId"));
    // W5b the same method evaluated: expUnsigned(generator, 1); JVM: the generator 0279be…1798.
    let w5b = match MethodCall::new(
        Constant::from(generator()).into(),
        sgroup_elem::EXPONENTIATE_UNSIGNED_METHOD.clone(),
        vec![Constant::from(UnsignedBigInt::from(1u32)).into()],
    ) {
        Ok(call) => ev(call.into(), 3),
        Err(e) => format!("Err(build: {e:?})"),
    };
    row("W5b GroupElement.expUnsigned(1) evaluated", "the generator 0279be…1798", w5b.clone(), w5b.contains("EC:0279be667e"));
    println!("VERDICT: {diverge} of 13 rows diverge from the JVM");
}
