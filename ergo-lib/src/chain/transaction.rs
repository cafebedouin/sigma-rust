//! Ergo transaction

mod data_input;
pub mod ergo_transaction;
pub mod input;
pub mod reduced;
pub(crate) mod storage_rent;
pub mod unsigned;

use alloc::string::String;
use alloc::vec::Vec;
use bounded_vec::BoundedVec;
use ergo_chain_types::blake2b256_hash;
use ergotree_interpreter::eval::env::Env;
use ergotree_interpreter::eval::extract_sigma_boolean;
use ergotree_interpreter::eval::EvalError;
use ergotree_interpreter::eval::ReductionDiagnosticInfo;
use ergotree_interpreter::sigma_protocol::verifier::verify_signature;
use ergotree_interpreter::sigma_protocol::verifier::TestVerifier;
use ergotree_interpreter::sigma_protocol::verifier::VerificationResult;
use ergotree_interpreter::sigma_protocol::verifier::Verifier;
use ergotree_interpreter::sigma_protocol::verifier::VerifierError;
use ergotree_ir::chain::context::Context;
pub use ergotree_ir::chain::context::TxIoVec;
use ergotree_ir::chain::ergo_box::BoxId;
use ergotree_ir::chain::ergo_box::ErgoBox;
use ergotree_ir::chain::ergo_box::ErgoBoxCandidate;
use ergotree_ir::chain::token::TokenId;
pub use ergotree_ir::chain::tx_id::TxId;
use ergotree_ir::chain::IndexSet;
use ergotree_ir::ergo_tree::ErgoTreeError;
use ergotree_ir::ergo_tree::ErgoTreeVersion;
use thiserror::Error;

pub use data_input::*;
use ergotree_interpreter::sigma_protocol::prover::ProofBytes;
use ergotree_ir::serialization::sigma_byte_reader::SigmaByteRead;
use ergotree_ir::serialization::sigma_byte_reader::MAX_ARRAY_LENGTH;
use ergotree_ir::serialization::sigma_byte_writer::SigmaByteWrite;
use ergotree_ir::serialization::sigma_byte_writer::SigmaByteWriter;
use ergotree_ir::serialization::SigmaParsingError;
use ergotree_ir::serialization::SigmaSerializable;
use ergotree_ir::serialization::SigmaSerializationError;
use ergotree_ir::serialization::SigmaSerializeResult;
pub use input::*;

use crate::wallet::signing::update_context;
use crate::wallet::signing::TransactionContext;
use crate::wallet::tx_context::TransactionContextError;

use self::ergo_transaction::TxValidationError;
use self::storage_rent::{storage_rent_verdict, StorageRentVerdict, STORAGE_CONTRACT_COST};
use self::unsigned::UnsignedTransaction;

use core::convert::TryFrom;
use core::convert::TryInto;
use core::iter::FromIterator;

use super::ergo_state_context::ErgoStateContext;

/**
 * ErgoTransaction is an atomic state transition operation. It destroys Boxes from the state
 * and creates new ones. If transaction is spending boxes protected by some non-trivial scripts,
 * its inputs should also contain proof of spending correctness - context extension (user-defined
 * key-value map) and data inputs (links to existing boxes in the state) that may be used during
 * script reduction to crypto, signatures that satisfies the remaining cryptographic protection
 * of the script.
 * Transactions are not encrypted, so it is possible to browse and view every transaction ever
 * collected into a block.
 */
#[cfg_attr(feature = "json", derive(serde::Deserialize))]
#[cfg_attr(
    feature = "json",
    serde(try_from = "super::json::transaction::TransactionJson")
)]
#[derive(Eq, Debug, Clone)]
pub struct Transaction {
    /// transaction id
    pub(crate) tx_id: TxId,
    /// The ErgoTree version the id, the message to sign and the JSON's values are written at:
    /// the version the transaction was read at, since ergo computes the id as it reads one
    /// (v6.0.6 `ErgoTransaction.scala:68`), or [`Transaction::BUILT_ID_VERSION`]
    pub(crate) id_version: ErgoTreeVersion,
    /// inputs, that will be spent by this transaction.
    pub inputs: TxIoVec<Input>,
    /// inputs, that are not going to be spent by transaction, but will be reachable from inputs
    /// scripts. `dataInputs` scripts will not be executed, thus their scripts costs are not
    /// included in transaction cost and they do not contain spending proofs.
    pub data_inputs: Option<TxIoVec<DataInput>>,

    /// box candidates to be created by this transaction. Differ from [`Self::outputs`] in that
    /// they do not include transaction id and index
    pub output_candidates: TxIoVec<ErgoBoxCandidate>,

    /// Boxes to be created by this transaction. Differ from [`Self::output_candidates`] in that
    /// they include transaction id and index
    pub outputs: TxIoVec<ErgoBox>,
}

// The id version shows in the id: two transactions read at different versions are equal
// unless it changed what their ids hash
impl PartialEq for Transaction {
    fn eq(&self, other: &Self) -> bool {
        self.tx_id == other.tx_id
            && self.inputs == other.inputs
            && self.data_inputs == other.data_inputs
            && self.output_candidates == other.output_candidates
            && self.outputs == other.outputs
    }
}

impl Transaction {
    /// Maximum number of outputs
    pub const MAX_OUTPUTS_COUNT: usize = u16::MAX as usize;

    /// The version a transaction built here writes its id and message to sign at: 3, which an
    /// ergo node reads a transaction from a peer at since 6.0 (v6.0.6
    /// `ErgoNodeViewSynchronizer.scala:793`). An unsigned transaction's are written there too.
    pub(crate) const BUILT_ID_VERSION: ErgoTreeVersion = ErgoTreeVersion::V3;

    /// Creates new transaction from vectors
    pub fn new_from_vec(
        inputs: Vec<Input>,
        data_inputs: Vec<DataInput>,
        output_candidates: Vec<ErgoBoxCandidate>,
    ) -> Result<Transaction, TransactionError> {
        Transaction::new_from_vec_at(
            inputs,
            data_inputs,
            output_candidates,
            Transaction::BUILT_ID_VERSION,
        )
    }

    /// Creates new transaction from vectors, writing its id and message to sign at
    /// `id_version` (see [`Transaction::new_at`])
    pub fn new_from_vec_at(
        inputs: Vec<Input>,
        data_inputs: Vec<DataInput>,
        output_candidates: Vec<ErgoBoxCandidate>,
        id_version: ErgoTreeVersion,
    ) -> Result<Transaction, TransactionError> {
        Ok(Transaction::new_at(
            inputs
                .try_into()
                .map_err(TransactionError::InvalidInputsCount)?,
            BoundedVec::opt_empty_vec(data_inputs)
                .map_err(TransactionError::InvalidDataInputsCount)?,
            output_candidates
                .try_into()
                .map_err(TransactionError::InvalidOutputCandidatesCount)?,
            id_version,
        )?)
    }

    /// Creates new transaction
    pub fn new(
        inputs: TxIoVec<Input>,
        data_inputs: Option<TxIoVec<DataInput>>,
        output_candidates: TxIoVec<ErgoBoxCandidate>,
    ) -> Result<Transaction, SigmaSerializationError> {
        Transaction::new_at(
            inputs,
            data_inputs,
            output_candidates,
            Transaction::BUILT_ID_VERSION,
        )
    }

    /// Creates new transaction, writing its id and message to sign at `id_version`.
    ///
    /// ergo computes the id as it constructs the transaction, under the version context of
    /// the moment (ergo 6.0.3 `ErgoTransaction.scala:68`). One read from a peer gets the
    /// activated version (`ErgoNodeViewSynchronizer.scala:778`). One built from JSON on the
    /// submission route gets the default context, below 3 (`TransactionsApiRoute.scala:171`,
    /// `ErgoBaseApiRoute.scala:121`), where an `Upcast` of a constant in a register or a
    /// context extension value is written as the constant. Write the transaction's bytes at
    /// the same version.
    pub fn new_at(
        inputs: TxIoVec<Input>,
        data_inputs: Option<TxIoVec<DataInput>>,
        output_candidates: TxIoVec<ErgoBoxCandidate>,
        id_version: ErgoTreeVersion,
    ) -> Result<Transaction, SigmaSerializationError> {
        let outputs_with_zero_tx_id =
            output_candidates
                .clone()
                .enumerated()
                .try_mapped_ref(|(idx, bc)| {
                    ErgoBox::from_box_candidate(bc, TxId::zero(), *idx as u16)
                })?;
        let tx_to_sign = Transaction {
            tx_id: TxId::zero(),
            id_version,
            inputs,
            data_inputs,
            output_candidates: output_candidates.clone(),
            outputs: outputs_with_zero_tx_id,
        };
        let tx_id = tx_to_sign.calc_tx_id()?;
        let outputs = output_candidates
            .enumerated()
            .try_mapped_ref(|(idx, bc)| ErgoBox::from_box_candidate(bc, tx_id, *idx as u16))?;
        Ok(Transaction {
            tx_id,
            outputs,
            ..tx_to_sign
        })
    }

    /// Create Transaction from UnsignedTransaction and an array of proofs in the same order as
    /// UnsignedTransaction.inputs
    pub fn from_unsigned_tx(
        unsigned_tx: UnsignedTransaction,
        proofs: Vec<ProofBytes>,
    ) -> Result<Self, TransactionError> {
        let inputs = unsigned_tx
            .inputs
            .enumerated()
            .try_mapped(|(index, unsigned_input)| {
                proofs
                    .get(index)
                    .map(|proof| Input::from_unsigned_input(unsigned_input, proof.clone()))
                    .ok_or_else(|| {
                        TransactionError::InvalidArgument(format!(
                            "no proof for input index: {}",
                            index
                        ))
                    })
            })?;
        Ok(Transaction::new(
            inputs,
            unsigned_tx.data_inputs,
            unsigned_tx.output_candidates,
        )?)
    }

    fn calc_tx_id(&self) -> Result<TxId, SigmaSerializationError> {
        let bytes = self.bytes_to_sign()?;
        Ok(TxId(blake2b256_hash(&bytes)))
    }

    /// Serialized tx with empty proofs, written at the version the id is
    pub fn bytes_to_sign(&self) -> Result<Vec<u8>, SigmaSerializationError> {
        let empty_proof_inputs = self.inputs.mapped_ref(|i| i.input_to_sign());
        let tx_to_sign = Transaction {
            inputs: empty_proof_inputs,
            ..(*self).clone()
        };
        let mut data = Vec::new();
        let mut w = SigmaByteWriter::new(&mut data, None);
        w.with_tree_version(self.id_version, |w| tx_to_sign.sigma_serialize(w))?;
        Ok(data)
    }

    /// Get transaction id
    pub fn id(&self) -> TxId {
        self.tx_id
    }

    /// Check the signature of the transaction's input corresponding
    /// to the given input box, guarded by P2PK script
    pub fn verify_p2pk_input(
        &self,
        input_box: ErgoBox,
    ) -> Result<bool, TransactionSignatureVerificationError> {
        #[allow(clippy::unwrap_used)]
        // since we have a tx with tx_id at this point, serialization is safe to unwrap
        let message = self.bytes_to_sign().unwrap();
        let input = self
            .inputs
            .iter()
            .find(|input| input.box_id == input_box.box_id())
            .ok_or_else(|| {
                TransactionSignatureVerificationError::InputNotFound(input_box.box_id())
            })?;
        let sb = extract_sigma_boolean(&input_box.ergo_tree.proposition()?)?;
        Ok(verify_signature(
            sb,
            message.as_slice(),
            input.spending_proof.proof.as_ref(),
        )?)
    }
}

#[allow(missing_docs)]
#[derive(Error, Debug)]
pub enum TransactionSignatureVerificationError {
    #[error("Input with id {0:?} not found")]
    InputNotFound(BoxId),
    #[error("input signature verification failed: {0:?}")]
    VerifierError(#[from] VerifierError),
    #[error("ErgoTreeError: {0}")]
    ErgoTreeError(#[from] ErgoTreeError),
    #[error("EvalError: {0}")]
    EvalError(#[from] EvalError),
}

/// Returns distinct token ids from all given ErgoBoxCandidate's
pub fn distinct_token_ids<'a, I>(output_candidates: I) -> IndexSet<TokenId>
where
    I: IntoIterator<Item = &'a ErgoBoxCandidate>,
{
    let token_ids = output_candidates
        .into_iter()
        .flat_map(|b| b.tokens.iter().flatten().map(|t| t.token_id));

    IndexSet::<_>::from_iter(token_ids)
}

impl SigmaSerializable for Transaction {
    #[allow(clippy::unwrap_used)]
    fn sigma_serialize<W: SigmaByteWrite>(&self, w: &mut W) -> SigmaSerializeResult {
        // At the writer's version: ergo writes a transaction under the version context around
        // it, a block's at the block version from v3 blocks (v6.0.6
        // `BlockTransactions.scala:150-160`)
        // reference implementation - https://github.com/ScorexFoundation/sigmastate-interpreter/blob/9b20cb110effd1987ff76699d637174a4b2fb441/sigmastate/src/main/scala/org/ergoplatform/ErgoLikeTransaction.scala#L112-L112
        w.put_usize_as_u16_unwrapped(self.inputs.len())?;
        self.inputs.iter().try_for_each(|i| i.sigma_serialize(w))?;
        if let Some(data_inputs) = &self.data_inputs {
            w.put_usize_as_u16_unwrapped(data_inputs.len())?;
            data_inputs.iter().try_for_each(|i| i.sigma_serialize(w))?;
        } else {
            w.put_u16(0)?;
        }

        // Serialize distinct ids of tokens in transaction outputs.
        let distinct_token_ids = distinct_token_ids(&self.output_candidates);

        // Note that `self.output_candidates` is of type `TxIoVec` which has a max length of
        // `u16::MAX`. Therefore the following unwrap is safe.
        w.put_u32(u32::try_from(distinct_token_ids.len()).unwrap())?;
        distinct_token_ids
            .iter()
            .try_for_each(|t_id| t_id.sigma_serialize(w))?;

        // serialize outputs
        w.put_usize_as_u16_unwrapped(self.output_candidates.len())?;
        self.output_candidates.iter().try_for_each(|o| {
            ErgoBoxCandidate::serialize_body_with_indexed_digests(o, Some(&distinct_token_ids), w)
        })?;
        Ok(())
    }

    fn sigma_parse<R: SigmaByteRead>(r: &mut R) -> Result<Self, SigmaParsingError> {
        // ergo's `ErgoTransactionSerializer.parse` reads each transaction on a new
        // `SigmaByteReader` (ergo v6.0.6 `ErgoTransaction.scala:497-503`), a block's
        // transactions included (`BlockTransactions.scala:187-200`). So a transaction starts
        // at level 0 with empty stores, whatever an earlier one left on the same stream.
        r.with_fresh_parse_state(|r| {
            // At the reader's version: ergo reads a transaction under the version context
            // around it, (3, 3) in a v6 block, the activated version from a peer
            // (`BlockTransactions.scala:184-202`, `ErgoNodeViewSynchronizer.scala:793`)
            // reference implementation - https://github.com/ScorexFoundation/sigmastate-interpreter/blob/9b20cb110effd1987ff76699d637174a4b2fb441/sigmastate/src/main/scala/org/ergoplatform/ErgoLikeTransaction.scala#L146-L146

            // parse transaction inputs
            let inputs_count = r.get_u16()?;
            let mut inputs = Vec::new();
            for _ in 0..inputs_count {
                inputs.push(Input::sigma_parse(r)?);
            }

            // parse transaction data inputs
            let data_inputs_count = r.get_u16()?;
            let mut data_inputs = Vec::new();
            for _ in 0..data_inputs_count {
                data_inputs.push(DataInput::sigma_parse(r)?);
            }

            // parse the ids of tokens in transaction outputs positionally, matching
            // sigmastate's `ErgoLikeTransactionSerializer.parse`, which indexes directly into
            // the wire `Array[TokenId]` without deduplicating. sigmastate reads the count
            // with `getUIntExact` and allocates with `safeNewArray`, which refuses more than
            // `MaxArrayLength` (v6.0.6 `ErgoLikeTransaction.scala:162-166`)
            let tokens_count = r.get_u32()?;
            if tokens_count as usize > MAX_ARRAY_LENGTH {
                return Err(SigmaParsingError::ArrayLengthExceeded(
                    tokens_count as usize,
                ));
            }
            let mut token_ids = Vec::new();
            for _ in 0..tokens_count {
                token_ids.push(TokenId::sigma_parse(r)?);
            }

            // parse outputs
            let outputs_count = r.get_u16()?;
            let mut outputs = Vec::new();
            for _ in 0..outputs_count {
                outputs.push(ErgoBoxCandidate::parse_body_with_indexed_digests_slice(
                    Some(&token_ids),
                    r,
                )?)
            }

            Transaction::new_from_vec_at(inputs, data_inputs, outputs, r.tree_version())
                .map_err(|e| SigmaParsingError::Misc(format!("{}", e)))
        })
    }
}

/// Error when working with Transaction
#[allow(missing_docs)]
#[derive(Error, Eq, PartialEq, Debug, Clone)]
pub enum TransactionError {
    #[error("Tx serialization error: {0}")]
    SigmaSerializationError(#[from] SigmaSerializationError),
    #[error("Tx innvalid argument: {0}")]
    InvalidArgument(String),
    #[error("Invalid Tx inputs: {0:?}")]
    InvalidInputsCount(bounded_vec::BoundedVecOutOfBounds),
    #[error("Invalid Tx output_candidates: {0:?}")]
    InvalidOutputCandidatesCount(bounded_vec::BoundedVecOutOfBounds),
    #[error("Invalid Tx data inputs: {0:?}")]
    InvalidDataInputsCount(bounded_vec::BoundedVecOutOfBounds),
    #[error("input with index {0} not found")]
    InputNofFound(usize),
}

/// Verify transaction input's proof
pub fn verify_tx_input_proof<'ctx>(
    tx_context: &'ctx TransactionContext<Transaction>,
    ctx: &mut Context<'ctx>,
    state_context: &ErgoStateContext,
    input_idx: usize,
    bytes_to_sign: &[u8],
) -> Result<VerificationResult, TxValidationError> {
    update_context(ctx, tx_context, input_idx)?;
    let input = tx_context
        .spending_tx
        .inputs
        .get(input_idx)
        .ok_or(TransactionContextError::InputBoxNotFound(input_idx))?;
    let input_box = tx_context
        .get_input_box(&input.box_id)
        .ok_or(TransactionContextError::InputBoxNotFound(input_idx))?;
    let verifier = TestVerifier;
    // Storage-rent branch of `ErgoInterpreter.verify` (`ErgoInterpreter.scala:66-87`):
    // a final verdict costing `StorageContractCost`, else ordinary script verification.
    match storage_rent_verdict(&input.spending_proof.proof, state_context, ctx) {
        StorageRentVerdict::Verdict(result) => Ok(VerificationResult {
            result,
            cost: STORAGE_CONTRACT_COST,
            diag: ReductionDiagnosticInfo {
                env: Env::empty(),
                pretty_printed_expr: None,
            },
        }),
        StorageRentVerdict::NotApplicable => verifier
            .verify(
                &input_box.ergo_tree,
                ctx,
                input.spending_proof.proof.clone(),
                bytes_to_sign,
            )
            .map_err(|e| TxValidationError::VerifierError(input_idx, e)),
    }
}

/// Arbitrary impl
#[cfg(feature = "arbitrary")]
#[allow(clippy::unwrap_used)]
pub mod arbitrary {

    use super::*;
    use proptest::prelude::*;
    use proptest::{arbitrary::Arbitrary, collection::vec};

    impl Arbitrary for Transaction {
        type Parameters = ();

        fn arbitrary_with(_args: Self::Parameters) -> Self::Strategy {
            (
                vec(any::<Input>(), 1..10),
                vec(any::<DataInput>(), 0..10),
                vec(any::<ErgoBoxCandidate>(), 1..10),
            )
                .prop_map(|(inputs, data_inputs, outputs)| {
                    Self::new_from_vec(inputs, data_inputs, outputs).unwrap()
                })
                .boxed()
        }
        type Strategy = BoxedStrategy<Self>;
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {

    use core::str::FromStr;

    use crate::chain::transaction::prover_result::ProverResult;

    use super::*;

    use ergotree_ir::{
        chain::{
            context_extension::ContextExtension,
            ergo_box::{box_value::BoxValue, NonMandatoryRegisterId, NonMandatoryRegisters},
        },
        ergo_tree::ErgoTree,
        mir::{constant::Constant, val_def::ValId},
        serialization::{
            constant_store::ConstantStore, sigma_byte_reader::from_bytes, sigma_serialize_roundtrip,
        },
        types::stype::SType,
        unsignedbigint256::UnsignedBigInt,
    };
    use indexmap::IndexMap;
    use proptest::prelude::*;
    use sigma_test_util::force_any_val;

    proptest! {

        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn tx_ser_roundtrip(v in any::<Transaction>()) {
            prop_assert_eq![sigma_serialize_roundtrip(&v), v];
        }


        #[test]
        fn tx_id_ser_roundtrip(v in any::<TxId>()) {
            prop_assert_eq![sigma_serialize_roundtrip(&v), v];
        }

    }

    #[test]
    fn test_v6_types() {
        // A transaction with an `UnsignedBigInt` register or context extension value builds, as
        // in ergo, which has no check there; rule 1019 rejects either when the transaction is
        // read (`ErgoBoxCandidate.scala:231-232`, `ContextExtension.scala:61-62`). Its output
        // fails the output checks too (`tx_context`).
        let output = ErgoBoxCandidate {
            value: BoxValue::SAFE_USER_MIN,
            ergo_tree: force_any_val::<ErgoTree>(),
            tokens: None,
            additional_registers: NonMandatoryRegisters::empty(),
            creation_height: 0,
        };
        let in_register = ErgoBoxCandidate {
            additional_registers: NonMandatoryRegisters::new([(
                NonMandatoryRegisterId::R4,
                Constant::from(UnsignedBigInt::from_str("0").unwrap()),
            )])
            .unwrap(),
            ..output.clone()
        };
        let in_extension = ContextExtension {
            values: IndexMap::from_iter([(0, UnsignedBigInt::from_str("0").unwrap().into())]),
        };
        for (extension, output) in [
            (ContextExtension::empty(), in_register),
            (in_extension, output),
        ] {
            let tx = Transaction::new_from_vec(
                vec![Input::new(
                    BoxId::zero(),
                    ProverResult {
                        proof: ProofBytes::Empty,
                        extension,
                    },
                )],
                vec![],
                vec![output],
            )
            .unwrap();
            assert!(matches!(
                Transaction::sigma_parse_bytes(&tx.sigma_serialize_bytes().unwrap()),
                Err(SigmaParsingError::V6TypeError)
            ));
        }
    }

    #[test]
    fn a_transaction_whose_output_tree_holds_a_small_tuple_type_does_not_build() {
        // SANTA cases 1 and 2 as an output's tree, at v0 and size-flagged at v3: ergo fails
        // building the transaction id, where it writes the tree again (`ErgoTransaction.scala:68`,
        // `ErgoBoxCandidate.scala:142`). A size-flagged tree used to degrade here and keep its
        // bytes, so the transaction built.
        for tree in [
            "00d1938c60010402010402",
            "0b0ad1938c60010402010402",
            "00d19360006000",
            "0b06d19360006000",
        ] {
            let output = ErgoBoxCandidate {
                value: BoxValue::SAFE_USER_MIN,
                ergo_tree: ErgoTree::sigma_parse_bytes(&base16::decode(tree).unwrap()).unwrap(),
                tokens: None,
                additional_registers: NonMandatoryRegisters::empty(),
                creation_height: 0,
            };
            let input = Input::new(
                BoxId::zero(),
                ProverResult {
                    proof: ProofBytes::Empty,
                    extension: ContextExtension::empty(),
                },
            );
            assert!(
                Transaction::new_from_vec(vec![input], vec![], vec![output]).is_err(),
                "{tree}"
            );
        }
    }

    #[test]
    fn a_transaction_with_a_small_tuple_in_an_input_extension() {
        // The same two values as in the register test below, in an input's context extension.
        // A transaction's bytes to sign carry each input's extension (`Input.scala:50`,
        // `inputToSign`), and ergo builds a transaction's id as it reads it
        // (`ErgoTransaction.scala:68`), so what sigmastate cannot write cannot be in a
        // transaction that reads: by reading for the extension; SANTA measured both values in
        // a register (cases 6a, 6b)
        let tx_with = |value: &str| {
            let extension = ContextExtension::sigma_parse_bytes(
                &base16::decode(&format!("0100{value}")).unwrap(),
            )
            .unwrap();
            let input = Input::new(
                BoxId::zero(),
                ProverResult {
                    proof: ProofBytes::Empty,
                    extension,
                },
            );
            let output = ErgoBoxCandidate {
                value: BoxValue::SAFE_USER_MIN,
                ergo_tree: ErgoTree::sigma_parse_bytes(&[0x00, 0x08, 0xd3]).unwrap(),
                tokens: None,
                additional_registers: NonMandatoryRegisters::empty(),
                creation_height: 0,
            };
            Transaction::new_from_vec(vec![input], vec![], vec![output])
        };
        // `((1), 1)`, a tuple expression holding a one-item tuple: builds and reads back
        let tx = tx_with("8602860104020402").unwrap();
        let bytes = tx.sigma_serialize_bytes().unwrap();
        assert_eq!(Transaction::sigma_parse_bytes(&bytes).unwrap(), tx);
        // a `(Int)` constant: the transaction does not build,
        assert!(matches!(
            tx_with("60010402"),
            Err(TransactionError::SigmaSerializationError(
                SigmaSerializationError::NotSupported(_)
            ))
        ));
        // and the first transaction's bytes with the constant in the expression's place do
        // not read
        let hex = base16::encode_lower(&bytes);
        assert_eq!(hex.matches("8602860104020402").count(), 1);
        let swapped = base16::decode(&hex.replace("8602860104020402", "60010402")).unwrap();
        assert!(matches!(
            Transaction::sigma_parse_bytes(&swapped),
            Err(SigmaParsingError::Misc(_))
        ));
    }

    #[test]
    fn a_transaction_with_a_small_tuple_output_does_not_build() {
        // ergo builds a transaction's id as it reads it (`ErgoTransaction.scala:68`), by writing
        // its outputs, and sigmastate cannot write a `(Int)` constant's type: SANTA measured the
        // read failing there (case 6a). A tuple expression holding a 1-item tuple writes as it
        // reads (case 6b), so that transaction builds and reads back.
        let input = Input::new(
            BoxId::zero(),
            ProverResult {
                proof: ProofBytes::Empty,
                extension: ContextExtension::empty(),
            },
        );
        let output = |register: &str| ErgoBoxCandidate {
            value: BoxValue::SAFE_USER_MIN,
            ergo_tree: ErgoTree::sigma_parse_bytes(&[0x00, 0x08, 0xd3]).unwrap(),
            tokens: None,
            additional_registers: NonMandatoryRegisters::try_from(vec![
                ergotree_ir::chain::ergo_box::RegisterValue::sigma_parse_bytes(
                    &base16::decode(register).unwrap(),
                ),
            ])
            .unwrap(),
            creation_height: 0,
        };
        assert!(
            Transaction::new_from_vec(vec![input.clone()], vec![], vec![output("60010402")])
                .is_err()
        );
        let tx = Transaction::new_from_vec(vec![input], vec![], vec![output("8602860104020402")])
            .unwrap();
        assert_eq!(
            Transaction::sigma_parse_bytes(&tx.sigma_serialize_bytes().unwrap()).unwrap(),
            tx
        );
    }

    #[test]
    #[cfg(feature = "json")]
    fn test_tx_id_calc() {
        let json = r#"
        {
      "id": "9148408c04c2e38a6402a7950d6157730fa7d49e9ab3b9cadec481d7769918e9",
      "inputs": [
        {
          "boxId": "9126af0675056b80d1fda7af9bf658464dbfa0b128afca7bf7dae18c27fe8456",
          "spendingProof": {
            "proofBytes": "",
            "extension": {}
          }
        }
      ],
      "dataInputs": [],
      "outputs": [
        {
          "boxId": "b979c439dc698ce5e823b21c722a6e23721af010e4df8c72de0bfd0c3d9ccf6b",
          "value": 74187765000000000,
          "ergoTree": "101004020e36100204a00b08cd0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798ea02d192a39a8cc7a7017300730110010204020404040004c0fd4f05808c82f5f6030580b8c9e5ae040580f882ad16040204c0944004c0f407040004000580f882ad16d19683030191a38cc7a7019683020193c2b2a57300007473017302830108cdeeac93a38cc7b2a573030001978302019683040193b1a5730493c2a7c2b2a573050093958fa3730673079973089c73097e9a730a9d99a3730b730c0599c1a7c1b2a5730d00938cc7b2a5730e0001a390c1a7730f",
          "assets": [],
          "creationHeight": 284761,
          "additionalRegisters": {},
          "transactionId": "9148408c04c2e38a6402a7950d6157730fa7d49e9ab3b9cadec481d7769918e9",
          "index": 0
        },
        {
          "boxId": "e56847ed19b3dc6b72828fcfb992fdf7310828cf291221269b7ffc72fd66706e",
          "value": 67500000000,
          "ergoTree": "100204a00b08cd021dde34603426402615658f1d970cfa7c7bd92ac81a8b16eeebff264d59ce4604ea02d192a39a8cc7a70173007301",
          "assets": [],
          "creationHeight": 284761,
          "additionalRegisters": {},
          "transactionId": "9148408c04c2e38a6402a7950d6157730fa7d49e9ab3b9cadec481d7769918e9",
          "index": 1
        }
      ]
    }"#;
        let res = serde_json::from_str(json);
        let t: Transaction = res.unwrap();
        let tx_id_str: String = t.id().into();
        assert_eq!(
            "9148408c04c2e38a6402a7950d6157730fa7d49e9ab3b9cadec481d7769918e9",
            tx_id_str
        )
    }

    /// Transaction::sigma_parse with a huge declared inputs count but no data
    /// must return Err without a multi-gigabyte pre-allocation.
    #[test]
    fn transaction_parse_huge_inputs_count_returns_err() {
        use ergotree_ir::serialization::SigmaSerializable;
        use sigma_ser::vlq_encode::WriteSigmaVlqExt;
        let mut data = Vec::new();
        let mut w =
            ergotree_ir::serialization::sigma_byte_writer::SigmaByteWriter::new(&mut data, None);
        w.put_u16(u16::MAX).unwrap();
        let result = Transaction::sigma_parse_bytes(&data);
        assert!(result.is_err());
    }

    /// A transaction spending one input (empty proof, context extension `extension`), with
    /// no data inputs and one 1 ERG output guarded by `tree` (creation height 1, no tokens,
    /// no registers)
    fn tx_bytes(extension: &[u8], tree: &[u8]) -> Vec<u8> {
        let mut bytes = vec![1];
        bytes.extend(
            base16::decode("a05d90c50251aea28100ccaa1da38004fb5a04154bfa300a600f3c10d130816a")
                .unwrap(),
        );
        bytes.push(0); // proof
        bytes.extend_from_slice(extension);
        bytes.extend_from_slice(&[0, 0, 1]); // data inputs, token ids, outputs
        bytes.extend(base16::decode("8094ebdc03").unwrap());
        bytes.extend_from_slice(tree);
        bytes.extend_from_slice(&[1, 0, 0]); // creation height, tokens, registers
        bytes
    }

    /// A size-flagged v0 tree `BoolToSigmaProp(LogicalNot^107(<0x75>))`: the unknown opcode
    /// 0x75 degrades it to `Unparsed`, leaving 109 levels behind on the reader
    fn tx_degrading_at_level_109() -> Vec<u8> {
        let mut tree = vec![0x08, 0x6d, 0xd1];
        tree.extend(core::iter::repeat_n(0xef, 107));
        tree.push(0x75);
        tx_bytes(&[0], &tree)
    }

    /// `BlockValue { ValDef(1, sigmaProp(true)) } ValUse(1)`
    fn tx_defining_val_1() -> Vec<u8> {
        tx_bytes(
            &[0],
            &[0x00, 0xd8, 0x01, 0xd6, 0x01, 0x08, 0xd3, 0x72, 0x01],
        )
    }

    /// Run `f` on a thread with a 32 MiB stack: a debug build takes ~40 KB of stack per
    /// expression level, and `tx_degrading_at_level_109` nests 109 of them.
    fn on_deep_stack(f: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new()
            .stack_size(32 * 1024 * 1024)
            .spawn(f)
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn transactions_on_one_reader_each_start_at_level_zero() {
        // The second transaction's `sigmaProp(true)` output takes two levels, which a reader
        // still at the first transaction's 109 would refuse at 111.
        on_deep_stack(|| {
            let second = tx_bytes(&[0], &[0x00, 0x08, 0xd3]);
            let mut r = from_bytes([tx_degrading_at_level_109(), second].concat());
            Transaction::sigma_parse(&mut r).unwrap();
            Transaction::sigma_parse(&mut r).unwrap();
        });
    }

    #[test]
    fn transactions_on_one_reader_do_not_share_val_def_types() {
        // `ValUse(1)` without a `ValDef` is rejected (sigmastate's `ValDefTypeStore` lookup
        // throws), also after a transaction that defined 1 on the same stream.
        let undefined_val_use = tx_bytes(&[0], &[0x00, 0x72, 0x01]);
        let mut r = from_bytes([tx_defining_val_1(), undefined_val_use].concat());
        Transaction::sigma_parse(&mut r).unwrap();
        assert!(matches!(
            Transaction::sigma_parse(&mut r),
            Err(SigmaParsingError::ValDefIdNotFound(ValId(1)))
        ));
    }

    #[test]
    fn transaction_parse_leaves_the_reader_state_as_it_found_it() {
        on_deep_stack(|| {
            for tx in [tx_degrading_at_level_109(), tx_defining_val_1()] {
                let mut r = from_bytes(&tx);
                r.set_level(5).unwrap();
                r.set_constant_store(ConstantStore::new(vec![1i32.into()]));
                r.val_def_type_store().insert(ValId(7), SType::SInt);
                r.set_deserialize(true);
                Transaction::sigma_parse(&mut r).unwrap();
                assert_eq!(r.level(), 5);
                assert_eq!(r.constant_store().get(0).unwrap().tpe, SType::SInt);
                assert_eq!(r.val_def_type_store().get(&ValId(7)), Some(&SType::SInt));
                assert!(r.val_def_type_store().get(&ValId(1)).is_none());
                assert!(r.was_deserialize());
            }
        });
    }

    #[test]
    fn function_type_code_in_a_transaction_is_an_error_not_a_panic() {
        // A constant of type `(Int) => Int`, in a context extension value and in a register.
        // Below ErgoTree version 3 sigmastate's `CheckTypeCode` rejects type code 112; from
        // version 3 it is the function type, whose data has no encoding
        // (`CoreDataSerializer.scala:144-146`).
        let sfunc = [0x70, 0x01, 0x04, 0x04, 0x00];
        let in_extension = tx_bytes(&[&[0x01, 0x01][..], &sfunc].concat(), &[0x00, 0x08, 0xd3]);
        for tx in [in_extension, tx_with_r4(&sfunc)] {
            assert!(matches!(
                parse_at(&tx, ErgoTreeVersion::V0),
                Err(SigmaParsingError::InvalidTypeCode(112))
            ));
            assert!(parse_at(&tx, ErgoTreeVersion::V3).is_err());
        }
    }

    #[test]
    fn a_tree_above_the_activated_version_fails_the_transaction_s_parse() {
        // SANTA `Transaction.tree_version_above_activated`, wire v6. A block of version 4 is
        // read under activated 3 (ergo v6.0.6 `BlockTransactions.scala:184-202`), and the
        // check reaches every tree in the transaction: an output's (#0, #4), a Box's in an
        // output's R4 (#12, #13) and a Box's in an input's context extension (#14, #15).
        // Each pair is the same transaction with a v4 tree, then with a v3 one.
        let v3 = ErgoTreeVersion::V3;
        for (i, hex) in [
            "0100a19de1b5fa998df5a48630a611180690abad5270c33f23a79baba2f8840d710000000001c0843d0c0208d3010000",
            "0100a19de1b5fa998df5a48630a611180690abad5270c33f23a79baba2f8840d710000000001c0843d0b0208d3010000",
            "0100a19de1b5fa998df5a48630a611180690abad5270c33f23a79baba2f8840d710000000001c0843d0008d301000163c0843d0c0208d3010000000000000000000000000000000000000000000000000000000000000000000000",
            "0100a19de1b5fa998df5a48630a611180690abad5270c33f23a79baba2f8840d710000000001c0843d0008d301000163c0843d0b0208d3010000000000000000000000000000000000000000000000000000000000000000000000",
            "0100a19de1b5fa998df5a48630a611180690abad5270c33f23a79baba2f8840d7100010063c0843d0c0208d3010000000000000000000000000000000000000000000000000000000000000000000000000001c0843d0008d3010000",
            "0100a19de1b5fa998df5a48630a611180690abad5270c33f23a79baba2f8840d7100010063c0843d0b0208d3010000000000000000000000000000000000000000000000000000000000000000000000000001c0843d0008d3010000",
        ]
        .into_iter()
        .enumerate()
        {
            let bytes = base16::decode(hex).unwrap();
            let parsed = from_bytes(&bytes).with_versions(v3, v3, Transaction::sigma_parse);
            if i % 2 == 0 {
                assert_eq!(
                    parsed.err(),
                    Some(SigmaParsingError::TreeVersionAboveActivated(4, 3)),
                    "{i}"
                );
            } else {
                assert!(parsed.is_ok(), "{i}");
            }
            // a block below version 4 is read with no context: any tree version parses
            assert!(Transaction::sigma_parse_bytes(&bytes).is_ok(), "{i}");
        }
    }

    #[test]
    fn transactions_read_one_after_another_are_each_under_the_activated_version() {
        // A block section: its transactions follow one another on one reader, each read
        // under the block's versions (ergo v6.0.6 `BlockTransactions.scala:184-202`). The
        // third one's output has a v4 tree, the first two's a v3 one.
        let v3 = ErgoTreeVersion::V3;
        let with_tree = |header: &str| {
            let hex = format!(
                "0100a19de1b5fa998df5a48630a611180690abad5270c33f23a79baba2f8840d7100\
                 00000001c0843d{header}0208d3010000"
            );
            base16::decode(hex.as_bytes()).unwrap()
        };
        let section = [with_tree("0b"), with_tree("0b"), with_tree("0c")].concat();
        let version_error = Some(SigmaParsingError::TreeVersionAboveActivated(4, 3));

        // each under its own scope
        let mut r = from_bytes(&section);
        assert!(r.with_versions(v3, v3, Transaction::sigma_parse).is_ok());
        assert!(r.with_versions(v3, v3, Transaction::sigma_parse).is_ok());
        assert_eq!(
            r.with_versions(v3, v3, Transaction::sigma_parse).err(),
            version_error
        );

        // all under one scope
        let mut r = from_bytes(&section);
        let read: Vec<_> = r.with_versions(v3, v3, |r| {
            (0..3).map(|_| Transaction::sigma_parse(r).err()).collect()
        });
        assert_eq!(read, [None, None, version_error]);

        // the scope ends with its closure: the third one, read after it, is under no context
        let mut r = from_bytes(&section);
        assert!(r.with_versions(v3, v3, Transaction::sigma_parse).is_ok());
        assert!(r.with_versions(v3, v3, Transaction::sigma_parse).is_ok());
        assert!(Transaction::sigma_parse(&mut r).is_ok());
    }

    /// `tx` read at `version`
    fn parse_at(tx: &[u8], version: ErgoTreeVersion) -> Result<Transaction, SigmaParsingError> {
        let mut r = from_bytes(tx);
        r.with_tree_version(version, Transaction::sigma_parse)
    }

    /// [`tx_bytes`] with an empty context extension, a `sigmaProp(true)` output tree and
    /// `value` as the output's R4
    fn tx_with_r4(value: &[u8]) -> Vec<u8> {
        let mut tx = tx_bytes(&[0], &[0x00, 0x08, 0xd3]);
        tx.pop(); // registers count
        tx.push(1);
        tx.extend_from_slice(value);
        tx
    }

    /// Each transaction has its twin's bytes to sign, its twin's id (the JVM's, as given) and
    /// its twin's output, at tree versions 0 and 3. sigmastate keeps the TEXT of a `String` and
    /// of a type variable's name, decoded by `new String(bytes, UTF_8)`, and writes the text
    /// back, so malformed bytes are written as the text's own
    fn assert_written_as_twins(rows: &[(Vec<u8>, Vec<u8>, &str)]) {
        for version in [ErgoTreeVersion::V0, ErgoTreeVersion::V3] {
            for (malformed, twin, id) in rows {
                let read = parse_at(malformed, version).unwrap();
                let read_twin = parse_at(twin, version).unwrap();
                assert_eq!(&read.bytes_to_sign().unwrap(), twin, "{id}");
                assert_eq!(read.id(), TxId(blake2b256_hash(twin)), "{id}");
                assert_eq!(base16::encode_lower(read.id().as_ref()), *id);
                assert_eq!(read_twin.id(), read.id(), "{id}");
                assert_eq!(
                    read.outputs.first().box_id(),
                    read_twin.outputs.first().box_id(),
                    "{id}"
                );
            }
        }
    }

    #[test]
    fn a_malformed_type_variable_name_is_written_as_the_jvm_writes_it() {
        // sigma-state 6.0.7 (the round's `measure/rows/tx.txt`): an overlong name, `E0 80 80`, is
        // three U+FFFD on the JVM
        let hex = |s: &str| base16::decode(s.as_bytes()).unwrap();
        assert_written_as_twins(&[
            // in an output's tree, `sigmaProp(Coll[T]().size == 0)`
            (
                tx_bytes(&[0], &hex("00d193b183006703e080800400")),
                tx_bytes(&[0], &hex("00d193b183006709efbfbdefbfbdefbfbd0400")),
                "aa0ab95837b4c976dccd3fe5686fd5c7eb3e3829be08b7c4096157d660a72b65",
            ),
            // the same tree with its size
            (
                tx_bytes(&[0], &hex("080cd193b183006703e080800400")),
                tx_bytes(&[0], &hex("0812d193b183006709efbfbdefbfbdefbfbd0400")),
                "a03835575e1b248c623bb2fd2a6e151feb3f3bdb16d7e22244d05951bd6811cb",
            ),
        ]);
    }

    #[test]
    fn a_malformed_string_is_written_as_the_jvm_writes_it() {
        // sigma-state 6.0.7 (the round's `measure/rows/tx.txt`): an encoded surrogate,
        // `ED A0 80`, is one U+FFFD on the JVM
        let (sur, repl) = (
            [0x66, 0x03, 0xed, 0xa0, 0x80],
            [0x66, 0x03, 0xef, 0xbf, 0xbd],
        );
        let hex = |s: &str| base16::decode(s.as_bytes()).unwrap();
        assert_written_as_twins(&[
            // in an output's R4
            (
                tx_with_r4(&sur),
                tx_with_r4(&repl),
                "5e2cec6f0eb46b55ca37a1b3f2cbd48c5e480648e0a353dbbfa5a4cdcc3525a1",
            ),
            // in a context extension value
            (
                tx_bytes(&[&[1, 0][..], &sur].concat(), &[0x00, 0x08, 0xd3]),
                tx_bytes(&[&[1, 0][..], &repl].concat(), &[0x00, 0x08, 0xd3]),
                "b1ca98ac374749fe25b46007abb66d4c7b35d05ce88fa46347b57396285f9237",
            ),
            // in an output's tree: `sigmaProp(Coll[String](..) == Coll[String](..))`
            (
                tx_bytes(&[0], &hex("00d1930c660103eda0800c660103efbfbd")),
                tx_bytes(&[0], &hex("00d1930c660103efbfbd0c660103efbfbd")),
                "ee6ae9ea55f417ff2071c433813f1cb9551d55c3fee42fb6ec890f95a739d86c",
            ),
        ]);
    }

    #[test]
    fn a_transaction_is_read_and_its_id_written_at_its_reader_s_version() {
        // ergo reads a v6 block's transactions at version context (3, 3), and one from a peer
        // at the activated version (v6.0.6 `BlockTransactions.scala:184-202`,
        // `ErgoNodeViewSynchronizer.scala:793`), and computes the id there
        // (`ErgoTransaction.scala:68`). From tree version 3, type code 112 is the function type
        // (`TypeSerializer.scala:211`): SANTA C2, an empty `Coll[(Int, Int) => Int]` as a
        // context extension value, and its twin `Coll[Int => Int]`. The input's proof is empty,
        // so the signed bytes are the transaction's own.
        for value in [
            &[0x83, 0x00, 0x70, 0x02, 0x04, 0x04, 0x04, 0x00][..],
            &[0x83, 0x00, 0x70, 0x01, 0x04, 0x04, 0x00],
        ] {
            let tx = tx_bytes(&[&[0x01, 0x00][..], value].concat(), &[0x00, 0x08, 0xd3]);
            let read = parse_at(&tx, ErgoTreeVersion::V3).unwrap();
            assert_eq!(read.id(), TxId(blake2b256_hash(&tx)), "{value:02x?}");
            assert_eq!(read.bytes_to_sign().unwrap(), tx, "{value:02x?}");
            assert!(
                matches!(
                    parse_at(&tx, ErgoTreeVersion::V0),
                    Err(SigmaParsingError::InvalidTypeCode(112))
                ),
                "{value:02x?}"
            );
        }
    }

    /// `bytes` with each `Upcast(1, Long)` written as the constant 1
    fn without_upcast(bytes: &[u8]) -> Vec<u8> {
        let upcast = [0x7e, 0x04, 0x02, 0x05];
        let mut out = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i..].starts_with(&upcast) {
                out.extend_from_slice(&[0x04, 0x02]);
                i += upcast.len();
            } else {
                out.push(bytes[i]);
                i += 1;
            }
        }
        out
    }

    #[test]
    fn an_upcast_of_a_constant_stays_in_the_id_from_version_3_and_leaves_an_output_s_id() {
        // SANTA X15, `Tuple(1, Upcast(1, Long))`, as a context extension value and as the
        // output's R4. ergo computes the id as it reads the transaction, and writes the output
        // under its default version context (1, 1) (`ErgoTransaction.scala:68`, `:171-175`);
        // below tree version 3 an `Upcast` of a constant is written as the constant
        // (`ValueSerializer.scala:157-169`). The input's proof is empty, so the signed bytes
        // are the transaction's own.
        let x15 = [0x86, 0x02, 0x04, 0x02, 0x7e, 0x04, 0x02, 0x05];
        let mut tx = tx_bytes(&[&[0x01, 0x00][..], &x15].concat(), &[0x00, 0x08, 0xd3]);
        tx.pop(); // registers count
        tx.push(1);
        tx.extend_from_slice(&x15);
        let stripped = without_upcast(&tx);
        assert_eq!(stripped.len(), tx.len() - 4);
        for (version, signed) in [(ErgoTreeVersion::V3, &tx), (ErgoTreeVersion::V0, &stripped)] {
            let read = parse_at(&tx, version).unwrap();
            assert_eq!(read.bytes_to_sign().unwrap(), *signed, "{version:?}");
            assert_eq!(read.id(), TxId(blake2b256_hash(signed)), "{version:?}");
            let output = read.outputs.first();
            let at_v3 = output.sigma_serialize_bytes().unwrap();
            let written = without_upcast(&at_v3);
            assert_eq!(written.len(), at_v3.len() - 2, "{version:?}");
            assert_eq!(output.bytes().unwrap(), written, "{version:?}");
            assert_eq!(
                output.box_id(),
                BoxId::from(blake2b256_hash(&written)),
                "{version:?}"
            );
        }
    }

    #[test]
    fn an_output_the_default_context_cannot_write_is_read() {
        // SANTA `evaluated-values-spend` entry 46: C2's twin as the output's R4. ergo reads the
        // transaction at (3, 3); its output checks then write the output under the default
        // context (1, 1), where a function type has no encoding (`TypeSerializer.scala:111`), and
        // fail it (`ErgoTransaction.scala:171-175`). Here too it reads, and the output's bytes
        // fail (`tx_context`'s output checks).
        let tx = tx_with_r4(&[0x83, 0x00, 0x70, 0x01, 0x04, 0x04, 0x00]);
        let read = parse_at(&tx, ErgoTreeVersion::V3).unwrap();
        assert!(read.outputs.first().bytes().is_err());
        assert!(matches!(
            parse_at(&tx, ErgoTreeVersion::V0),
            Err(SigmaParsingError::InvalidTypeCode(112))
        ));
    }

    #[test]
    fn tx_output_keeps_span_and_rewritten_id() {
        // SANTA `sized-tree-output-bytes` #0: output 0's tree `08 03 08 d3` declares 3 for its
        // 2-byte body. Inside the transaction its `propositionBytes` is the tree as received
        // (`ErgoBoxCandidate.scala:50`); the output's bytes and id, and the transaction's own
        // bytes and id, are written again with the true size (`:142`).
        let tx_hex = "0199509187fae8656914d07649bcefe907fafd4e1878291df38b94ddba482429a8388de1bbf72f7ed248fdd915ce98851730a2e17b8182ea81213804f1afd7288c06c0e6470c4554fe6e69bc3a064ac039236676d0381e97a95300000002c0843d080308d3010000c08faedc030008d3010000";
        assert_eq!(tx_hex.matches("c0843d080308d3").count(), 1);
        let rewritten_hex = tx_hex.replace("c0843d080308d3", "c0843d080208d3");
        let tx = Transaction::sigma_parse_bytes(&base16::decode(tx_hex).unwrap()).unwrap();
        let rewritten =
            Transaction::sigma_parse_bytes(&base16::decode(&rewritten_hex).unwrap()).unwrap();
        let out = tx.outputs.first();
        assert_eq!(
            out.script_bytes().unwrap(),
            vec![0x08, 0x03, 0x08, 0xd3u8 as i8]
        );
        assert_eq!(out.bytes().unwrap()[3..7], [0x08, 0x02, 0x08, 0xd3]);
        assert_eq!(out.box_id(), rewritten.outputs.first().box_id());
        assert_eq!(
            base16::encode_lower(&tx.sigma_serialize_bytes().unwrap()),
            rewritten_hex
        );
        assert_eq!(tx.id(), rewritten.id());
    }

    #[test]
    fn output_tree_header_bits_reach_the_tx_id() {
        // SANTA `Transaction.tree_header_bits`: sigmastate writes an output tree's header
        // byte back whole, bits 5-7 included, so the id hashes the output as received. The
        // input's proof is empty, so the signed bytes are the transaction's own.
        for tree in [
            &[0x28, 0x02, 0x08, 0xd3][..],
            &[0x48, 0x02, 0x08, 0xd3],
            &[0x88, 0x02, 0x08, 0xd3],
            &[0xe8, 0x02, 0x08, 0xd3],
            &[0xe0, 0x08, 0xd3],
        ] {
            let bytes = tx_bytes(&[0], tree);
            let tx = Transaction::sigma_parse_bytes(&bytes).unwrap();
            assert_eq!(tx.id(), TxId(blake2b256_hash(&bytes)), "{tree:02x?}");
        }
    }

    #[test]
    fn an_inputs_count_written_above_u32_is_its_low_32_bits() {
        // sigmastate reads the inputs count with `getUShort` (`ErgoLikeTransaction.scala:148`),
        // which narrows it to an `Int` before its range check: written as 2^32 + 1, it is one
        // input, and the id is over the count re-encoded
        let canonical = tx_bytes(&[0], &[0x00, 0x08, 0xd3]);
        let mut wrapped = vec![0x81, 0x80, 0x80, 0x80, 0x10];
        wrapped.extend_from_slice(&canonical[1..]);
        let tx = Transaction::sigma_parse_bytes(&wrapped).unwrap();
        assert_eq!(tx.sigma_serialize_bytes().unwrap(), canonical);
        assert_eq!(tx.id(), TxId(blake2b256_hash(&canonical)));
    }

    #[test]
    fn a_tokens_count_above_max_array_length_rejects() {
        // sigmastate reads the count of distinct token ids with `getUIntExact` and allocates
        // with `safeNewArray` (`ErgoLikeTransaction.scala:162-166`): 100001 is refused before
        // an id is read
        let canonical = tx_bytes(&[0], &[0x00, 0x08, 0xd3]);
        // the input count, the box id, an empty proof and extension, no data inputs
        let tokens_count_at = 1 + 32 + 2 + 1;
        assert_eq!(canonical[tokens_count_at], 0);
        let bytes = [
            &canonical[..tokens_count_at],
            &[0xa1, 0x8d, 0x06],
            &canonical[tokens_count_at + 1..],
        ]
        .concat();
        assert!(matches!(
            Transaction::sigma_parse_bytes(&bytes),
            Err(SigmaParsingError::ArrayLengthExceeded(n)) if n == MAX_ARRAY_LENGTH + 1
        ));
    }

    #[test]
    fn deeply_nested_extension_value_types_end_in_an_error_on_a_2_mib_stack() {
        // `Coll^n[Byte]` as a context extension value: type `0c`×(n−2) `1a`, then data
        // nested all the way down (`01`×(n−1) `00`) or an empty outer collection (`00`). On
        // a 2 MiB stack, a tokio worker's, each ends at `MaxTypeDepth` instead of running the
        // recursive type parse out of stack.
        for (n, nested_data) in [(2000, true), (2500, true), (2000, false), (2500, false)] {
            let mut value = vec![0x0c; n - 2];
            value.push(0x1a);
            if nested_data {
                value.extend(core::iter::repeat_n(0x01, n - 1));
            }
            value.push(0x00);
            let tx = tx_bytes(&[&[0x01, 0x01][..], &value].concat(), &[0x00, 0x08, 0xd3]);
            let res = std::thread::Builder::new()
                .stack_size(2 << 20)
                .spawn(move || Transaction::sigma_parse_bytes(&tx).err())
                .unwrap()
                .join()
                .unwrap();
            assert!(
                matches!(res, Some(SigmaParsingError::TypeDepthExceeded(9))),
                "n = {n}, nested data = {nested_data}: {res:?}"
            );
        }
    }

    #[test]
    fn explicit_type_args_transactions_round_trip() {
        // SANTA `vectors/wire/v6/authored/Transaction.explicit_type_args.json`, `none` and `some`
        for tx_hex in [
            "0147623256f4e5b1cb9a35db412d50d1d358dee0dc41424024bac40bba7f5573ef0000000001c0843d1b0800d1e6db6a0add04010000",
            "0147623256f4e5b1cb9a35db412d50d1d358dee0dc41424024bac40bba7f5573ef0000000001c0843d1b0d01040ad1e6dc6a09dd01730004010000",
        ] {
            let tx = Transaction::sigma_parse_bytes(&base16::decode(tx_hex.as_bytes()).unwrap())
                .unwrap();
            let output = tx.outputs.iter().next().unwrap();
            assert!(
                matches!(output.ergo_tree, ErgoTree::Parsed(_)),
                "{tx_hex}: {:?}",
                output.ergo_tree
            );
            assert_eq!(
                base16::encode_lower(&tx.sigma_serialize_bytes().unwrap()),
                tx_hex
            );
        }
    }

    /// Build raw wire transaction bytes with an explicit positional token table and one
    /// output referencing `(digest_index, amount)`.
    fn wire_tx_with_token_table(
        token_table: &[TokenId],
        output_token_refs: &[(u32, u64)],
    ) -> Vec<u8> {
        use ergotree_ir::serialization::sigma_byte_writer::SigmaByteWriter;
        use sigma_ser::vlq_encode::WriteSigmaVlqExt;
        use std::io::Write;

        let mut data = Vec::new();
        let mut w = SigmaByteWriter::new(&mut data, None);
        // 1 input with empty proof and empty context extension
        w.put_u16(1).unwrap();
        w.write_all(
            &base16::decode("a05d90c50251aea28100ccaa1da38004fb5a04154bfa300a600f3c10d130816a")
                .unwrap(),
        )
        .unwrap();
        w.put_u16(0).unwrap(); // empty proof bytes
        w.put_u8(0).unwrap(); // empty context extension
                              // 0 data inputs
        w.put_u16(0).unwrap();
        // positional wire token table (may contain duplicate TokenIds)
        w.put_u32(token_table.len() as u32).unwrap();
        for tid in token_table {
            tid.sigma_serialize(&mut w).unwrap();
        }
        // 1 output referencing token_table by positional digest index
        w.put_u16(1).unwrap();
        w.put_u64(1_000_000_000).unwrap(); // 1 ERG
        w.write_all(&[0x00, 0x08, 0xd3]).unwrap(); // sigmaProp(true)
        w.put_u32(1).unwrap(); // creation_height
        w.put_u8(output_token_refs.len() as u8).unwrap();
        for &(digest_idx, amount) in output_token_refs {
            w.put_u32(digest_idx).unwrap();
            w.put_u64(amount).unwrap();
        }
        w.put_u8(0).unwrap(); // 0 additional registers
        data
    }

    #[test]
    fn transaction_parse_duplicate_token_table_resolves_positional_index() {
        use ergo_chain_types::Digest32;
        use ergotree_ir::chain::ergo_box::box_value::BoxValue;
        use ergotree_ir::chain::ergo_box::{BoxTokens, ErgoBoxCandidate, NonMandatoryRegisters};
        use ergotree_ir::chain::token::{Token, TokenAmount};
        use ergotree_ir::ergo_tree::ErgoTree;

        let t_a: TokenId = Digest32::from([0xaa; 32]).into();
        let t_b: TokenId = Digest32::from([0xbb; 32]).into();
        let t_c: TokenId = Digest32::from([0xcc; 32]).into();

        // Duplicate entry at indices 0 and 1 shifts subsequent entries if deduplicated into an
        // IndexSet; positional indexing (matching sigmastate's Array[TokenId]) must resolve
        // digest index 2 to `t_b`, not `t_c`.
        let wire = wire_tx_with_token_table(&[t_a, t_a, t_b, t_c], &[(2, 10)]);
        let parsed = Transaction::sigma_parse_bytes(&wire).unwrap();

        let parsed_tokens = parsed.output_candidates.first().tokens.as_ref().unwrap();
        assert_eq!(parsed_tokens.len(), 1);
        assert_eq!(parsed_tokens.first().token_id, t_b);
        assert_eq!(u64::from(parsed_tokens.first().amount), 10);

        // Compare BoxId, TxId, and bytes_to_sign against the canonical transaction holding `t_b`.
        let canonical = Transaction::new_from_vec(
            parsed.inputs.as_vec().clone(),
            vec![],
            vec![ErgoBoxCandidate {
                value: BoxValue::try_from(1_000_000_000u64).unwrap(),
                ergo_tree: ErgoTree::sigma_parse_bytes(&[0x00, 0x08, 0xd3]).unwrap(),
                tokens: Some(
                    BoxTokens::from_vec(vec![Token {
                        token_id: t_b,
                        amount: TokenAmount::try_from(10u64).unwrap(),
                    }])
                    .unwrap(),
                ),
                additional_registers: NonMandatoryRegisters::empty(),
                creation_height: 1,
            }],
        )
        .unwrap();
        assert_eq!(parsed.id(), canonical.id());
        assert_eq!(
            parsed.outputs.first().box_id(),
            canonical.outputs.first().box_id()
        );
        assert_eq!(
            parsed.bytes_to_sign().unwrap(),
            canonical.bytes_to_sign().unwrap()
        );
    }

    #[test]
    fn transaction_parse_duplicate_token_table_last_index_succeeds() {
        use ergo_chain_types::Digest32;

        let t_a: TokenId = Digest32::from([0x11; 32]).into();
        let t_b: TokenId = Digest32::from([0x22; 32]).into();

        // Wire token table length is 3; deduplicating would shrink it to 2 and wrongly reject
        // valid index 2.
        let wire = wire_tx_with_token_table(&[t_a, t_a, t_b], &[(2, 5)]);
        let parsed = Transaction::sigma_parse_bytes(&wire).unwrap();
        let parsed_tokens = parsed.output_candidates.first().tokens.as_ref().unwrap();
        assert_eq!(parsed_tokens.len(), 1);
        assert_eq!(parsed_tokens.first().token_id, t_b);
        assert_eq!(u64::from(parsed_tokens.first().amount), 5);
    }

    #[test]
    fn transaction_parse_duplicate_token_table_oob_index_errors() {
        use ergo_chain_types::Digest32;

        let t_a: TokenId = Digest32::from([0x11; 32]).into();
        let t_b: TokenId = Digest32::from([0x22; 32]).into();

        let wire = wire_tx_with_token_table(&[t_a, t_a, t_b], &[(3, 5)]);
        assert!(matches!(
            Transaction::sigma_parse_bytes(&wire),
            Err(SigmaParsingError::Misc(_))
        ));
    }

    #[test]
    fn transaction_parse_huge_tokens_count_returns_err() {
        use ergotree_ir::serialization::sigma_byte_writer::SigmaByteWriter;
        use sigma_ser::vlq_encode::WriteSigmaVlqExt;

        let max_tokens = MAX_ARRAY_LENGTH as u32;

        // At cap with EOF: must return Err without pre-allocating from the wire count.
        let mut at_cap = Vec::new();
        let mut w = SigmaByteWriter::new(&mut at_cap, None);
        w.put_u16(0).unwrap(); // inputs
        w.put_u16(0).unwrap(); // data inputs
        w.put_u32(max_tokens).unwrap(); // tokens_count at cap, truncated stream
        assert!(Transaction::sigma_parse_bytes(&at_cap).is_err());

        // Above cap: must fail with ArrayLengthExceeded.
        let mut over_cap = Vec::new();
        let mut w = SigmaByteWriter::new(&mut over_cap, None);
        w.put_u16(0).unwrap();
        w.put_u16(0).unwrap();
        w.put_u32(max_tokens + 1).unwrap();
        assert!(matches!(
            Transaction::sigma_parse_bytes(&over_cap),
            Err(SigmaParsingError::ArrayLengthExceeded(_))
        ));
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod unwritable_name_tests {
    //! A transaction that holds a type variable name whose text is longer than 255 bytes has
    //! no id: sigmastate's type writer throws (v6.0.6 `TypeSerializer.scala:122-126`), and
    //! ergo computes the id as it constructs the transaction (ergo v6.0.6
    //! `ErgoTransaction.scala:68`), inside `ErgoTransactionSerializer.parse` (`:497-503`). The
    //! ids and the throws are the sigma-state 6.0.7 jars' (the round's `measure/rows/tx.txt`
    //! and `tx2.txt`, `out/tx-jvm.txt`, `out/tx2-jvm.txt`).
    use super::Transaction;
    use ergotree_ir::ergo_tree::ErgoTreeVersion;
    use ergotree_ir::serialization::sigma_byte_reader::from_bytes;
    use ergotree_ir::serialization::sigma_byte_reader::SigmaByteRead;
    use ergotree_ir::serialization::SigmaParsingError;
    use ergotree_ir::serialization::SigmaSerializable;

    /// Where the name is, and the jars' ids for the names `a255`, `ff85` and `mix255`
    type Form = (&'static str, fn(&[u8]) -> Vec<u8>, [&'static str; 3]);

    fn h(hex: &str) -> Vec<u8> {
        base16::decode(hex.as_bytes()).unwrap()
    }
    /// `sigmaProp(Coll[T]().size == 0)` with the name as `T`
    fn body(name: &[u8]) -> Vec<u8> {
        [
            h("d193b1830067"),
            vec![name.len() as u8],
            name.to_vec(),
            h("0400"),
        ]
        .concat()
    }
    fn tree_unsized(name: &[u8]) -> Vec<u8> {
        [h("00"), body(name)].concat()
    }
    fn tree_sized(header: u8, name: &[u8]) -> Vec<u8> {
        let body = body(name);
        // a body of 128 to 16,383 bytes: a two-byte length
        let len = [(body.len() & 0x7f) as u8 | 0x80, (body.len() >> 7) as u8];
        [vec![header], len.to_vec(), body].concat()
    }
    /// A box of that tree, as a Box constant's data
    fn boxed(name: &[u8]) -> Vec<u8> {
        [
            h("c0843d"),
            tree_unsized(name),
            h("010000"),
            vec![0x11; 32],
            h("00"),
        ]
        .concat()
    }
    /// One input, one output of `tree` with `registers`; `extension` is the input's
    fn tx(tree: &[u8], registers: &[u8], extension: &[u8]) -> Vec<u8> {
        [
            h("01a05d90c50251aea28100ccaa1da38004fb5a04154bfa300a600f3c10d130816a00"),
            extension.to_vec(),
            h("0000018094ebdc03"),
            tree.to_vec(),
            h("0100"),
            registers.to_vec(),
        ]
        .concat()
    }
    /// A v0 tree of a `SigmaProp` constant
    const TRIVIAL: &str = "0008d3";

    fn in_an_unsized_tree(name: &[u8]) -> Vec<u8> {
        tx(&tree_unsized(name), &h("00"), &h("00"))
    }
    fn in_a_sized_tree_of_version_3(name: &[u8]) -> Vec<u8> {
        tx(&tree_sized(0x0b, name), &h("00"), &h("00"))
    }
    fn in_a_sized_tree_of_version_0(name: &[u8]) -> Vec<u8> {
        tx(&tree_sized(0x08, name), &h("00"), &h("00"))
    }
    fn in_a_box_in_a_register(name: &[u8]) -> Vec<u8> {
        tx(&h(TRIVIAL), &[h("0163"), boxed(name)].concat(), &h("00"))
    }
    fn in_a_box_in_a_collection_in_a_register(name: &[u8]) -> Vec<u8> {
        tx(
            &h(TRIVIAL),
            &[h("010c6301"), boxed(name)].concat(),
            &h("00"),
        )
    }
    fn in_a_box_in_a_context_extension(name: &[u8]) -> Vec<u8> {
        tx(&h(TRIVIAL), &h("00"), &[h("010163"), boxed(name)].concat())
    }

    fn read(bytes: &[u8]) -> Result<Transaction, SigmaParsingError> {
        from_bytes(bytes).with_tree_version(ErgoTreeVersion::V3, Transaction::sigma_parse)
    }

    #[test]
    fn a_transaction_with_a_name_the_writer_refuses_is_not_read() {
        let forms: [Form; 6] = [
            (
                "an unsized tree",
                in_an_unsized_tree,
                [
                    "36fb578df910b7bd32dfaabe8f31f3d91f2fbcb76a3ceaaf91e2b61d6f658fe9",
                    "3ec2f2e1a9f8037227e644c147f89b4de0939245dc8abd6b19da8be14eb08c94",
                    "31fce9db68dfe7e1ac96c68eb630f9c6db273ff94c93d464d165d1a3d8aec31f",
                ],
            ),
            (
                "a sized tree of version 3",
                in_a_sized_tree_of_version_3,
                [
                    "d35a7470b47cb6ecd1a4e089f6bc03540c537c5ac4a64f7ada4a68b0445f24e6",
                    "cddcc8ffb82f038f012dd02f511861113e5d87b369d0a3ac36b6c30c9fb387e3",
                    "831e21638493f2a5552c2e6d1f4c43e996686b07790778396a7d8ffabbc6f100",
                ],
            ),
            (
                "a sized tree of version 0",
                in_a_sized_tree_of_version_0,
                [
                    "305b64a1f0eff45495a80ca450ba07d6bb10545d22c14c874e92dce415fd6965",
                    "14e575e4c9fa0abc1e63b81e723540c90346da8a1e430d7cbf676d1117ea5c84",
                    "5e062480b0768d6adb25b9dafd71d9f5b993f135409c3ebf3a22a2cf10abd571",
                ],
            ),
            (
                "a Box constant in a register",
                in_a_box_in_a_register,
                [
                    "de45d3b74b1dbb9df9b360ec312fba2ff041d32cdb3205fd5f3f5526cb443c67",
                    "b37ca0dab86ba7a9388968bd1f054922228f1e76112f6f3871676dc996546d4f",
                    "1c74b2509828031bc2f371e4b4fbebc6d0ab33fa7c3fdc24ea56cdeee4bbb1bc",
                ],
            ),
            (
                "a Box constant in a collection in a register",
                in_a_box_in_a_collection_in_a_register,
                [
                    "f02fa5e80218bfb288a495c3164124856a6a64a479589186da7feb3fdc44ea96",
                    "bb08dd923ffbbe487bd94e35d02ba33473e7b8eb742b4ffae27c613f71345df9",
                    "ffce2a4ae89ca4afbe8ee9f81b9ae7c3769fac9f74b41a3ff31e28d1c2f610ca",
                ],
            ),
            (
                "a Box constant in a context extension value",
                in_a_box_in_a_context_extension,
                [
                    "fdedcd64ad96547a667a4d2de29dc0afeee229887ce13c671cd1df3e96c6abe5",
                    "1bd2d08dd7d62299d6b117a3cd1ebfe2c9d9b85f88cfff3f3e27d000aacd8831",
                    "5cc4bee4a12983ffeb0956ccd5db5c71f7f5a276d9d48668ca9c72dcdbd64fc2",
                ],
            ),
        ];
        let with_ff = |a: usize| [vec![b'a'; a], vec![0xff]].concat();
        // a text of 255 bytes: the jars' id
        let written = [vec![b'a'; 255], vec![0xff; 85], with_ff(252)];
        // a text of 256, 258 and 765 bytes: `ID-THROWS` on the jars
        let refused = [with_ff(253), vec![0xff; 86], vec![0xff; 255]];
        for (form, build, ids) in forms {
            for (name, id) in written.iter().zip(ids) {
                let tx = read(&build(name)).unwrap();
                assert_eq!(base16::encode_lower(tx.id().as_ref()), id, "{form}");
            }
            for name in &refused {
                let res = read(&build(name));
                // the reader hands the id's failure on as text: the type writer's refusal
                assert!(
                    matches!(&res, Err(SigmaParsingError::Misc(text)) if text.contains("out of unsigned byte range")),
                    "{form}: {res:?}"
                );
            }
        }
    }
}
