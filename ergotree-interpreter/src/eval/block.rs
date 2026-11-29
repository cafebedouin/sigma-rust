use ergotree_ir::mir::block::BlockValue;
use ergotree_ir::mir::constant::TryExtractInto;
use ergotree_ir::mir::val_def::{ValDef, ValId};
use ergotree_ir::mir::value::Value;
use ergotree_ir::source_span::Spanned;
use hashbrown::HashMap;

use crate::eval::env::Env;
use crate::eval::Context;
use crate::eval::EvalError;
use crate::eval::Evaluable;

/// The binding each id had before a block first rebinds it (`None`: it had none).
type Saved<'ctx> = HashMap<ValId, Option<Value<'ctx>>>;

/// Evaluate a block's items in order, binding each value to its id in `env`, then its result.
/// `BlockValue.eval` checks each value against its `ValDef`'s type, and the result against the
/// result's (`values.scala:1027`, `:1034`). With `saved`, the binding an id had before its first
/// rebinding here is recorded there, so the caller can restore `env`.
fn eval_items<'ctx>(
    block: &BlockValue,
    env: &mut Env<'ctx>,
    ctx: &Context<'ctx>,
    mut saved: Option<&mut Saved<'ctx>>,
) -> Result<Value<'ctx>, EvalError> {
    ctx.add_per_item_jit_cost(1, 1, 10, block.items.len() as u32)?;
    for i in &block.items {
        // TODO: new try_extract_spanned_into?
        let spanned_val_def = &i.clone().try_extract_into::<Spanned<ValDef>>()?;
        let val_def = spanned_val_def.expr();
        let idx = val_def.id;
        let v: Value = val_def.rhs.eval(env, ctx)?;
        crate::eval::check_value_of_type(&val_def.rhs.tpe(), &v, ctx.tree_version())?;
        ctx.add_jit_cost(crate::eval::ADD_TO_ENV_COST)?;
        if let Some(s) = saved.as_deref_mut() {
            s.entry(idx).or_insert_with(|| env.get(idx).cloned());
        }
        env.insert(idx, v);
    }
    let res = block.result.eval(env, ctx)?;
    crate::eval::check_value_of_type(&block.result.tpe(), &res, ctx.tree_version())?;
    Ok(res)
}

/// Evaluate the tree's root `BlockValue`, keeping its bindings in `env` for
/// `ReductionDiagnosticInfo`; nested blocks restore `env` through `BlockValue::eval`.
pub(crate) fn eval_keeping_env<'ctx>(
    block: &BlockValue,
    env: &mut Env<'ctx>,
    ctx: &Context<'ctx>,
) -> Result<Value<'ctx>, EvalError> {
    eval_items(block, env, ctx, None)
}

impl Evaluable for BlockValue {
    fn eval<'ctx>(
        &self,
        env: &mut Env<'ctx>,
        ctx: &Context<'ctx>,
    ) -> Result<Value<'ctx>, EvalError> {
        // sigmastate evaluates a block in an extension of the caller's immutable environment
        // (`BlockValue.eval`, `values.scala:1020-1036`): what the block binds is gone when it
        // ends, on every exit, and an outer binding it shadows (once or more) comes back.
        let mut saved = Saved::new();
        let res = eval_items(self, env, ctx, Some(&mut saved));
        for (idx, orig_value) in saved {
            match orig_value {
                Some(v) => env.insert(idx, v),
                None => env.remove(&idx),
            }
        }
        res
    }
}

#[allow(clippy::panic)]
#[allow(clippy::unwrap_used)]
#[cfg(test)]
mod tests {
    use ergotree_ir::mir::block::BlockValue;
    use ergotree_ir::mir::expr::Expr;
    use ergotree_ir::mir::val_def::ValDef;
    use ergotree_ir::serialization::sigma_serialize_roundtrip;
    use proptest::prelude::*;

    proptest! {

        #[test]
        fn ser_roundtrip(block in any::<BlockValue>()) {
            let e = Expr::BlockValue(block.into());
            prop_assert_eq![sigma_serialize_roundtrip(&e), e];
        }
    }

    // Parity gap: Scala charges ADD_TO_ENV_COST (5 JIT) per ValDef inserted
    // into the interpreter env. Pre-fix, sigma-rust only paid BlockValue's
    // per-item base (1 + ceil(n/10)) and the rhs eval cost, so every ValDef
    // undercounted by 5 JIT vs the Scala reference. Observed on mainnet tx
    // 518acec… @ 700032: 4 ValDefs × 5 = 20 JIT short on block cost.
    #[test]
    fn block_value_charges_add_to_env_per_val_def() {
        use crate::eval::test_util::try_eval_out;
        use alloc::boxed::Box;
        use ergotree_ir::chain::context::Context;
        use sigma_test_util::force_any_val;

        let run = |n_val_defs: u32| -> u64 {
            let ctx = force_any_val::<Context>();
            let before = ctx.jit_cost_value();
            let items: alloc::vec::Vec<Expr> = (1..=n_val_defs)
                .map(|i| {
                    ValDef {
                        id: i.into(),
                        tpe_args: vec![],
                        rhs: Box::new(Expr::Const((i as i32).into())),
                    }
                    .into()
                })
                .collect();
            let expr: Expr = Expr::BlockValue(
                BlockValue {
                    items,
                    result: Box::new(Expr::Const(0i32.into())),
                }
                .into(),
            );
            let _: i32 = try_eval_out(&expr, &ctx).unwrap();
            ctx.jit_cost_value() - before
        };

        // Both 1 and 4 ValDefs fall in the same BlockValue chunk (chunk_size=10),
        // so the block base cost is identical; per-ValDef cost = rhs Const (5) +
        // ADD_TO_ENV_COST (5) = 10. Delta (4 - 1) × 10 = 30 post-fix.
        // Pre-fix (no ADD_TO_ENV) would give delta 3 × 5 = 15.
        let delta_1 = run(1);
        let delta_4 = run(4);
        assert_eq!(
            delta_4 - delta_1,
            30,
            "BlockValue must charge ADD_TO_ENV_COST (5 JIT) per ValDef on top \
             of the rhs Const eval (5); got {} JIT delta between 4-valdef and \
             1-valdef blocks, expected 30.",
            delta_4 - delta_1,
        );
    }
}

// The tests of ergoplatform/sigma-rust#1039 (a-shannon), with `ValDef`'s `tpe_args`.
#[allow(clippy::panic, clippy::unwrap_used)]
#[cfg(test)]
mod scope_tests {
    use alloc::boxed::Box;
    use alloc::vec;
    use ergotree_ir::mir::bin_op::{ArithOp, BinOp, BinOpKind, RelationOp};
    use ergotree_ir::mir::block::BlockValue;
    use ergotree_ir::mir::expr::Expr;
    use ergotree_ir::mir::val_def::ValDef;
    use ergotree_ir::mir::val_use::ValUse;
    use ergotree_ir::serialization::sigma_serialize_roundtrip;
    use ergotree_ir::types::stype::SType;
    use sigma_test_util::force_any_val;

    use crate::eval::env::Env;
    use crate::eval::test_util::{eval_out_wo_ctx, try_eval_out_wo_ctx};
    use crate::eval::{Context, EvalError, Evaluable};

    fn val_def(id: u32, rhs: Expr) -> Expr {
        ValDef {
            id: id.into(),
            tpe_args: vec![],
            rhs: Box::new(rhs),
        }
        .into()
    }

    fn val_use_int(id: u32) -> Expr {
        ValUse {
            val_id: id.into(),
            tpe: SType::SInt,
        }
        .into()
    }

    fn plus(left: Expr, right: Expr) -> Expr {
        BinOp {
            kind: BinOpKind::Arith(ArithOp::Plus),
            left: Box::new(left),
            right: Box::new(right),
        }
        .into()
    }

    fn eq(left: Expr, right: Expr) -> Expr {
        BinOp {
            kind: BinOpKind::Relation(RelationOp::Eq),
            left: Box::new(left),
            right: Box::new(right),
        }
        .into()
    }

    fn unwrap_spanned(err: &EvalError) -> &EvalError {
        match err {
            EvalError::Spanned(s) => unwrap_spanned(&s.error),
            other => other,
        }
    }

    #[test]
    fn sibling_blocks_at_empty_env_do_not_leak_val_defs() {
        // ({ val v1 = 1; v1 }) == ({ val v2 = 2; v1 })
        let left_block: Expr = BlockValue {
            items: vec![val_def(1, 1i32.into())],
            result: Box::new(val_use_int(1)),
        }
        .into();
        let right_block: Expr = BlockValue {
            items: vec![val_def(2, 2i32.into())],
            result: Box::new(val_use_int(1)),
        }
        .into();
        let expr = eq(left_block, right_block);
        let roundtripped = sigma_serialize_roundtrip(&expr);
        let err = try_eval_out_wo_ctx::<bool>(&roundtripped).unwrap_err();
        assert!(
            matches!(unwrap_spanned(&err), EvalError::NotFound(_)),
            "expected unbound ValUse(1) in sibling block, got {:?}",
            err
        );
    }

    #[test]
    fn duplicate_val_id_shadowing_restores_outer_binding() {
        // { val v1 = 5; ({ val v1 = 10; val v1 = v1 + 10; v1 } + v1) == 25 }
        let inner_block: Expr = BlockValue {
            items: vec![
                val_def(1, 10i32.into()),
                val_def(1, plus(val_use_int(1), 10i32.into())),
            ],
            result: Box::new(val_use_int(1)),
        }
        .into();
        let outer_block: Expr = BlockValue {
            items: vec![val_def(1, 5i32.into())],
            result: Box::new(eq(plus(inner_block, val_use_int(1)), 25i32.into())),
        }
        .into();
        let roundtripped = sigma_serialize_roundtrip(&outer_block);
        assert!(eval_out_wo_ctx::<bool>(&roundtripped));
    }

    #[test]
    fn duplicate_fresh_val_id_in_nested_block_does_not_escape() {
        // { val v9 = 1; { val v1 = 10; val v1 = 20; v1 } + v1 }
        let inner_block: Expr = BlockValue {
            items: vec![val_def(1, 10i32.into()), val_def(1, 20i32.into())],
            result: Box::new(val_use_int(1)),
        }
        .into();
        let outer_block: Expr = BlockValue {
            items: vec![val_def(9, 1i32.into())],
            result: Box::new(plus(inner_block, val_use_int(1))),
        }
        .into();
        let roundtripped = sigma_serialize_roundtrip(&outer_block);
        let err = try_eval_out_wo_ctx::<i32>(&roundtripped).unwrap_err();
        assert!(
            matches!(unwrap_spanned(&err), EvalError::NotFound(_)),
            "expected unbound ValUse(1) after nested block, got {:?}",
            err
        );
    }

    #[test]
    fn error_mid_block_restores_env() {
        // { val v1 = 10; val v3 = 99; val v2 = 1 / 0; v1 } with outer v1 = 5 and v2/v3 absent.
        let div_by_zero: Expr = BinOp {
            kind: BinOpKind::Arith(ArithOp::Divide),
            left: Box::new(1i32.into()),
            right: Box::new(0i32.into()),
        }
        .into();
        let block = BlockValue {
            items: vec![
                val_def(1, 10i32.into()),
                val_def(3, 99i32.into()),
                val_def(2, div_by_zero),
            ],
            result: Box::new(val_use_int(1)),
        };
        let ctx = force_any_val::<Context>();
        let mut env = Env::empty();
        env.insert(1.into(), 5i32.into());
        let err = block.eval(&mut env, &ctx).unwrap_err();
        assert!(
            matches!(unwrap_spanned(&err), EvalError::ArithmeticException(_)),
            "expected ArithmeticException, got {:?}",
            err
        );
        assert_eq!(env.get(1.into()), Some(&5i32.into()));
        assert_eq!(env.get(2.into()), None);
        assert_eq!(env.get(3.into()), None);
    }

    // #1039's fifth test (a root block whose item is not a ValDef) is not ported: such a tree
    // is refused when it is built or parsed here (`BlockItemNotValDef`), as sigmastate refuses it.
}
