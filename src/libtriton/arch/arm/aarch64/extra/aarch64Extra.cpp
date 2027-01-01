//! \file
/*
**  Copyright (C) - Triton
**
**  This program is under the terms of the Apache License 2.0.
*/

#include "aarch64Extra.hpp"

#include <string>
#include <vector>

#include <triton/aarch64Specifications.hpp>
#include <triton/cpuSize.hpp>
#include <triton/exceptions.hpp>


namespace triton {
  namespace arch {
    namespace arm {
      namespace aarch64 {

        AArch64ExtraSemantics::AArch64ExtraSemantics(AArch64Semantics* sem)
            : sem(sem), astCtxt(sem->astCtxt) {
        }


        bool AArch64ExtraSemantics::vasInfo(triton::arch::arm::vas_e vas,
                                            triton::uint32& lanes,
                                            triton::uint32& laneBits) const {
          switch (vas) {
            case triton::arch::arm::ID_VAS_16B: lanes = 16; laneBits = 8;   return true;
            case triton::arch::arm::ID_VAS_8B:  lanes = 8;  laneBits = 8;   return true;
            case triton::arch::arm::ID_VAS_4B:  lanes = 4;  laneBits = 8;   return true;
            case triton::arch::arm::ID_VAS_1B:  lanes = 1;  laneBits = 8;   return true;
            case triton::arch::arm::ID_VAS_8H:  lanes = 8;  laneBits = 16;  return true;
            case triton::arch::arm::ID_VAS_4H:  lanes = 4;  laneBits = 16;  return true;
            case triton::arch::arm::ID_VAS_2H:  lanes = 2;  laneBits = 16;  return true;
            case triton::arch::arm::ID_VAS_1H:  lanes = 1;  laneBits = 16;  return true;
            case triton::arch::arm::ID_VAS_4S:  lanes = 4;  laneBits = 32;  return true;
            case triton::arch::arm::ID_VAS_2S:  lanes = 2;  laneBits = 32;  return true;
            case triton::arch::arm::ID_VAS_1S:  lanes = 1;  laneBits = 32;  return true;
            case triton::arch::arm::ID_VAS_2D:  lanes = 2;  laneBits = 64;  return true;
            case triton::arch::arm::ID_VAS_1D:  lanes = 1;  laneBits = 64;  return true;
            default: return false;
          }
        }


        triton::ast::SharedAbstractNode AArch64ExtraSemantics::laneOf(
            const triton::ast::SharedAbstractNode& node,
            triton::uint32 laneBits, triton::uint32 idx) const {
          triton::uint32 low = idx * laneBits;
          triton::uint32 high = low + laneBits - 1;
          return this->astCtxt->extract(high, low, node);
        }


        triton::ast::SharedAbstractNode AArch64ExtraSemantics::concatLanes(
            const std::vector<triton::ast::SharedAbstractNode>& lanes) const {
          auto node = lanes.back();
          for (triton::sint32 i = static_cast<triton::sint32>(lanes.size()) - 2; i >= 0; --i) {
            node = this->astCtxt->concat(node, lanes[static_cast<std::size_t>(i)]);
          }
          return node;
        }


        triton::ast::SharedAbstractNode AArch64ExtraSemantics::fitVector(
            const triton::ast::SharedAbstractNode& node, triton::uint32 viewBits) const {
          const triton::uint32 full = triton::bitsize::dqword;
          triton::uint32 bits = node->getBitvectorSize();
          if (bits == full) {
            return node;
          }
          if (bits < full) {
            return this->astCtxt->zx(full - bits, node);
          }
          return this->astCtxt->extract(full - 1, 0, node);
        }


        triton::ast::SharedAbstractNode AArch64ExtraSemantics::vectorAst(
            triton::arch::Instruction& inst, triton::arch::OperandWrapper& op) const {
          auto node = this->sem->symbolicEngine->getOperandAst(inst, op);
          triton::uint32 bits = node->getBitvectorSize();
          const triton::uint32 full = triton::bitsize::dqword;
          if (bits < full) {
            return this->astCtxt->zx(full - bits, node);
          }
          if (bits > full) {
            return this->astCtxt->extract(full - 1, 0, node);
          }
          return node;
        }


        triton::ast::SharedAbstractNode AArch64ExtraSemantics::immLane(
            triton::arch::Instruction& inst, triton::arch::OperandWrapper& op,
            triton::uint32 laneBits) const {
          auto node = this->sem->symbolicEngine->getOperandAst(inst, op);
          triton::uint32 bits = node->getBitvectorSize();
          if (bits == laneBits) {
            return node;
          }
          if (bits > laneBits) {
            return this->astCtxt->extract(laneBits - 1, 0, node);
          }
          return this->astCtxt->zx(laneBits - bits, node);
        }


        void AArch64ExtraSemantics::commit(triton::arch::Instruction& inst,
                                           triton::arch::OperandWrapper& dst,
                                           const triton::ast::SharedAbstractNode& node,
                                           const std::string& comment, bool tainted) {
          auto expr = this->sem->symbolicEngine->createSymbolicExpression(inst, node, dst, comment);
          expr->isTainted = this->sem->taintEngine->setTaint(dst, tainted);
          this->sem->controlFlow_s(inst);
        }


        // ------------------------------------------------------------------
        // DUP Vd.<T>, Vn[idx] / DUP Vd.<T>, Rn / DUP Vd.<T>, #imm
        // ------------------------------------------------------------------
        void AArch64ExtraSemantics::dup_s(triton::arch::Instruction& inst) {
          auto& dst = inst.operands[0];
          auto& src = inst.operands[1];
          triton::uint32 lanes = 0, laneBits = 0;
          if (!this->vasInfo(dst.getConstRegister().getVASType(), lanes, laneBits)) {
            this->sem->exception = triton::arch::FAULT_UD;
            return;
          }
          auto op = this->sem->symbolicEngine->getOperandAst(inst, src);
          triton::uint32 bits = op->getBitvectorSize();
          triton::ast::SharedAbstractNode lane;
          if (bits > laneBits) {
            lane = this->astCtxt->extract(laneBits - 1, 0, op);
          }
          else if (bits < laneBits) {
            lane = this->astCtxt->zx(laneBits - bits, op);
          }
          else {
            lane = op;
          }
          std::vector<triton::ast::SharedAbstractNode> out(lanes, lane);
          auto node = this->fitVector(this->concatLanes(out), lanes * laneBits);
          this->commit(inst, dst, node, "DUP (extra) operation",
                       this->sem->taintEngine->isTainted(src));
        }


        // ------------------------------------------------------------------
        // SHL Vd.<T>, Vn.<T>, #shift
        // ------------------------------------------------------------------
        void AArch64ExtraSemantics::shl_s(triton::arch::Instruction& inst) {
          auto& dst = inst.operands[0];
          auto& src = inst.operands[1];
          auto& immOp = inst.operands[2];
          triton::uint32 lanes = 0, laneBits = 0;
          if (!this->vasInfo(dst.getConstRegister().getVASType(), lanes, laneBits)) {
            this->sem->exception = triton::arch::FAULT_UD;
            return;
          }
          triton::uint32 sh = static_cast<triton::uint32>(immOp.getConstImmediate().getValue()) & (laneBits - 1);
          auto op = this->vectorAst(inst, src);
          auto shNode = this->astCtxt->bv(sh, laneBits);
          std::vector<triton::ast::SharedAbstractNode> out;
          out.reserve(lanes);
          for (triton::uint32 i = 0; i < lanes; ++i) {
            out.push_back(this->astCtxt->bvshl(this->laneOf(op, laneBits, i), shNode));
          }
          auto node = this->fitVector(this->concatLanes(out), lanes * laneBits);
          this->commit(inst, dst, node, "SHL (extra) operation",
                       this->sem->taintEngine->isTainted(src));
        }


        // ------------------------------------------------------------------
        // USHR Vd.<T>, Vn.<T>, #shift
        // ------------------------------------------------------------------
        void AArch64ExtraSemantics::ushr_s(triton::arch::Instruction& inst) {
          auto& dst = inst.operands[0];
          auto& src = inst.operands[1];
          auto& immOp = inst.operands[2];
          triton::uint32 lanes = 0, laneBits = 0;
          if (!this->vasInfo(dst.getConstRegister().getVASType(), lanes, laneBits)) {
            this->sem->exception = triton::arch::FAULT_UD;
            return;
          }
          triton::uint32 sh = static_cast<triton::uint32>(immOp.getConstImmediate().getValue()) & (laneBits - 1);
          auto op = this->vectorAst(inst, src);
          auto shNode = this->astCtxt->bv(sh, laneBits);
          std::vector<triton::ast::SharedAbstractNode> out;
          out.reserve(lanes);
          for (triton::uint32 i = 0; i < lanes; ++i) {
            out.push_back(this->astCtxt->bvlshr(this->laneOf(op, laneBits, i), shNode));
          }
          auto node = this->fitVector(this->concatLanes(out), lanes * laneBits);
          this->commit(inst, dst, node, "USHR (extra) operation",
                       this->sem->taintEngine->isTainted(src));
        }


        // ------------------------------------------------------------------
        // XTN2 Vd.<T2>, Vn.<T>  (upper half narrowed, lower half preserved)
        // ------------------------------------------------------------------
        void AArch64ExtraSemantics::xtn2_s(triton::arch::Instruction& inst) {
          auto& dst = inst.operands[0];
          auto& src = inst.operands[1];
          triton::uint32 dLanes = 0, dLaneBits = 0, sLanes = 0, sLaneBits = 0;
          if (!this->vasInfo(dst.getConstRegister().getVASType(), dLanes, dLaneBits) ||
              !this->vasInfo(src.getConstRegister().getVASType(), sLanes, sLaneBits) ||
              dLanes != 2 * sLanes || dLaneBits * 2 != sLaneBits) {
            this->sem->exception = triton::arch::FAULT_UD;
            return;
          }
          auto dstOld = this->vectorAst(inst, dst);
          auto srcOp = this->vectorAst(inst, src);
          triton::uint32 lowerBits = (dLanes / 2) * dLaneBits;
          auto lower = this->astCtxt->extract(lowerBits - 1, 0, dstOld);
          std::vector<triton::ast::SharedAbstractNode> upperLanes;
          upperLanes.reserve(sLanes);
          for (triton::uint32 i = 0; i < sLanes; ++i) {
            auto lane = this->laneOf(srcOp, sLaneBits, i);
            upperLanes.push_back(this->astCtxt->extract(dLaneBits - 1, 0, lane));
          }
          auto upper = this->concatLanes(upperLanes);
          auto node = this->astCtxt->concat(upper, lower);
          bool tainted = this->sem->taintEngine->isTainted(dst) | this->sem->taintEngine->isTainted(src);
          this->commit(inst, dst, node, "XTN2 (extra) operation", tainted);
        }


        // ------------------------------------------------------------------
        // USHLL / USHLL2 Vd.<T2>, Vn.<T>, #shift  (zero-extending widen)
        // ------------------------------------------------------------------
        void AArch64ExtraSemantics::ushll_s(triton::arch::Instruction& inst, bool upper) {
          auto& dst = inst.operands[0];
          auto& src = inst.operands[1];
          auto& immOp = inst.operands[2];
          triton::uint32 dLanes = 0, dLaneBits = 0, sLanes = 0, sLaneBits = 0;
          if (!this->vasInfo(dst.getConstRegister().getVASType(), dLanes, dLaneBits) ||
              !this->vasInfo(src.getConstRegister().getVASType(), sLanes, sLaneBits) ||
              dLaneBits != 2 * sLaneBits) {
            this->sem->exception = triton::arch::FAULT_UD;
            return;
          }
          triton::uint32 start = 0;
          if (upper) {
            if (sLanes != 2 * dLanes) {
              this->sem->exception = triton::arch::FAULT_UD;
              return;
            }
            start = dLanes;
          }
          else if (sLanes < dLanes || start + dLanes > sLanes) {
            this->sem->exception = triton::arch::FAULT_UD;
            return;
          }
          triton::uint32 sh = static_cast<triton::uint32>(immOp.getConstImmediate().getValue()) & (dLaneBits - 1);
          auto srcOp = this->vectorAst(inst, src);
          auto shNode = this->astCtxt->bv(sh, dLaneBits);
          std::vector<triton::ast::SharedAbstractNode> out;
          out.reserve(dLanes);
          for (triton::uint32 i = 0; i < dLanes; ++i) {
            auto lane = this->laneOf(srcOp, sLaneBits, start + i);
            auto ext = this->astCtxt->zx(dLaneBits - sLaneBits, lane);
            out.push_back(this->astCtxt->bvshl(ext, shNode));
          }
          auto node = this->fitVector(this->concatLanes(out), dLanes * dLaneBits);
          this->commit(inst, dst, node, "USHLL (extra) operation",
                       this->sem->taintEngine->isTainted(src));
        }


        // ------------------------------------------------------------------
        // EXT Vd.16B, Vn.16B, Vm.16B, #index
        // ------------------------------------------------------------------
        void AArch64ExtraSemantics::ext_s(triton::arch::Instruction& inst) {
          auto& dst = inst.operands[0];
          auto& src1 = inst.operands[1];
          auto& src2 = inst.operands[2];
          auto& immOp = inst.operands[3];
          triton::uint32 byteIndex = static_cast<triton::uint32>(immOp.getConstImmediate().getValue()) & 0xF;
          auto op1 = this->vectorAst(inst, src1);
          auto op2 = this->vectorAst(inst, src2);
          auto cat = this->astCtxt->concat(op1, op2);
          triton::ast::SharedAbstractNode node;
          if (byteIndex == 0) {
            node = this->astCtxt->extract(127, 0, cat);
          }
          else {
            triton::uint32 low = byteIndex * 8;
            node = this->astCtxt->extract(low + 127, low, cat);
          }
          bool tainted = this->sem->taintEngine->isTainted(src1) | this->sem->taintEngine->isTainted(src2);
          this->commit(inst, dst, node, "EXT (extra) operation", tainted);
        }


        // ------------------------------------------------------------------
        // REV64 Vd.<T>, Vn.<T>  (reverse elements inside each 64-bit block)
        // ------------------------------------------------------------------
        void AArch64ExtraSemantics::rev64_s(triton::arch::Instruction& inst) {
          auto& dst = inst.operands[0];
          auto& src = inst.operands[1];
          triton::uint32 lanes = 0, laneBits = 0;
          if (!this->vasInfo(dst.getConstRegister().getVASType(), lanes, laneBits) ||
              (64 % laneBits) != 0) {
            this->sem->exception = triton::arch::FAULT_UD;
            return;
          }
          triton::uint32 viewBits = lanes * laneBits;
          triton::uint32 blocks = viewBits / 64;
          triton::uint32 lpb = 64 / laneBits;
          auto op = this->vectorAst(inst, src);
          std::vector<triton::ast::SharedAbstractNode> out(lanes);
          for (triton::uint32 b = 0; b < blocks; ++b) {
            for (triton::uint32 w = 0; w < lpb; ++w) {
              triton::uint32 srcIdx = b * lpb + (lpb - 1 - w);
              out[b * lpb + w] = this->laneOf(op, laneBits, srcIdx);
            }
          }
          auto node = this->fitVector(this->concatLanes(out), viewBits);
          this->commit(inst, dst, node, "REV64 (extra) operation",
                       this->sem->taintEngine->isTainted(src));
        }


        // ------------------------------------------------------------------
        // CMEQ Vd.<T>, Vn.<T>, Vm.<T> / CMEQ Vd.<T>, Vn.<T>, #0
        // ------------------------------------------------------------------
        void AArch64ExtraSemantics::cmeq_s(triton::arch::Instruction& inst) {
          auto& dst = inst.operands[0];
          auto& src1 = inst.operands[1];
          auto& src2 = inst.operands[2];
          triton::uint32 lanes = 0, laneBits = 0;
          if (!this->vasInfo(dst.getConstRegister().getVASType(), lanes, laneBits)) {
            this->sem->exception = triton::arch::FAULT_UD;
            return;
          }
          auto op1 = this->vectorAst(inst, src1);
          bool immForm = (src2.getType() == triton::arch::OP_IMM);
          triton::ast::SharedAbstractNode op2;
          triton::uint64 mask = (laneBits == 64) ? ~static_cast<triton::uint64>(0)
                                                   : ((static_cast<triton::uint64>(1) << laneBits) - 1);
          triton::uint64 immVal = 0;
          if (immForm) {
            immVal = static_cast<triton::uint64>(src2.getConstImmediate().getValue()) & mask;
          }
          else {
            op2 = this->vectorAst(inst, src2);
          }
          auto ones = this->astCtxt->bv(mask, laneBits);
          auto zeros = this->astCtxt->bv(static_cast<triton::uint64>(0), laneBits);
          std::vector<triton::ast::SharedAbstractNode> out;
          out.reserve(lanes);
          for (triton::uint32 i = 0; i < lanes; ++i) {
            auto l1 = this->laneOf(op1, laneBits, i);
            auto l2 = immForm ? this->astCtxt->bv(immVal, laneBits) : this->laneOf(op2, laneBits, i);
            out.push_back(this->astCtxt->ite(this->astCtxt->equal(l1, l2), ones, zeros));
          }
          bool tainted = this->sem->taintEngine->isTainted(src1) | this->sem->taintEngine->isTainted(src2);
          auto node = this->fitVector(this->concatLanes(out), lanes * laneBits);
          this->commit(inst, dst, node, "CMEQ (extra) operation", tainted);
        }


        // ------------------------------------------------------------------
        // MLA Vd.<T>, Vn.<T>, Vm.<T>  (Vd = Vd + Vn * Vm per lane)
        // ------------------------------------------------------------------
        void AArch64ExtraSemantics::mla_s(triton::arch::Instruction& inst) {
          auto& dst = inst.operands[0];
          auto& src1 = inst.operands[1];
          auto& src2 = inst.operands[2];
          triton::uint32 lanes = 0, laneBits = 0;
          if (!this->vasInfo(dst.getConstRegister().getVASType(), lanes, laneBits)) {
            this->sem->exception = triton::arch::FAULT_UD;
            return;
          }
          auto old = this->vectorAst(inst, dst);
          auto op1 = this->vectorAst(inst, src1);
          auto op2 = this->vectorAst(inst, src2);
          std::vector<triton::ast::SharedAbstractNode> out;
          out.reserve(lanes);
          for (triton::uint32 i = 0; i < lanes; ++i) {
            auto prod = this->astCtxt->bvmul(this->laneOf(op1, laneBits, i), this->laneOf(op2, laneBits, i));
            out.push_back(this->astCtxt->bvadd(this->laneOf(old, laneBits, i), prod));
          }
          bool tainted = this->sem->taintEngine->isTainted(dst) |
                         this->sem->taintEngine->isTainted(src1) |
                         this->sem->taintEngine->isTainted(src2);
          auto node = this->fitVector(this->concatLanes(out), lanes * laneBits);
          this->commit(inst, dst, node, "MLA (extra) operation", tainted);
        }


        // ------------------------------------------------------------------
        // USHL Vd.<T>, Vn.<T>, Vm.<T>  (unsigned variable shift, signed amount)
        // ------------------------------------------------------------------
        void AArch64ExtraSemantics::ushl_s(triton::arch::Instruction& inst) {
          auto& dst = inst.operands[0];
          auto& src1 = inst.operands[1];
          auto& src2 = inst.operands[2];
          triton::uint32 lanes = 0, laneBits = 0;
          if (!this->vasInfo(dst.getConstRegister().getVASType(), lanes, laneBits)) {
            this->sem->exception = triton::arch::FAULT_UD;
            return;
          }
          auto op1 = this->vectorAst(inst, src1);
          auto op2 = this->vectorAst(inst, src2);
          auto zero = this->astCtxt->bv(static_cast<triton::uint64>(0), laneBits);
          std::vector<triton::ast::SharedAbstractNode> out;
          out.reserve(lanes);
          for (triton::uint32 i = 0; i < lanes; ++i) {
            auto v = this->laneOf(op1, laneBits, i);
            auto sh = this->laneOf(op2, laneBits, i);
            auto cond = this->astCtxt->bvsge(sh, zero);
            auto left = this->astCtxt->bvshl(v, sh);
            auto right = this->astCtxt->bvlshr(v, this->astCtxt->bvneg(sh));
            out.push_back(this->astCtxt->ite(cond, left, right));
          }
          bool tainted = this->sem->taintEngine->isTainted(src1) | this->sem->taintEngine->isTainted(src2);
          auto node = this->fitVector(this->concatLanes(out), lanes * laneBits);
          this->commit(inst, dst, node, "USHL (extra) operation", tainted);
        }


        // ------------------------------------------------------------------
        // MVNI Vd.<T>, #imm{, shift}
        // ------------------------------------------------------------------
        void AArch64ExtraSemantics::mvni_s(triton::arch::Instruction& inst) {
          auto& dst = inst.operands[0];
          auto& src = inst.operands[1];
          triton::uint32 lanes = 0, laneBits = 0;
          if (!this->vasInfo(dst.getConstRegister().getVASType(), lanes, laneBits)) {
            this->sem->exception = triton::arch::FAULT_UD;
            return;
          }
          auto lane = this->astCtxt->bvnot(this->immLane(inst, src, laneBits));
          std::vector<triton::ast::SharedAbstractNode> out(lanes, lane);
          auto node = this->fitVector(this->concatLanes(out), lanes * laneBits);
          this->commit(inst, dst, node, "MVNI (extra) operation",
                       this->sem->taintEngine->isTainted(src));
        }


        // ------------------------------------------------------------------
        // BSL / BIF / BIT Vd.16B, Vn.16B, Vm.16B
        //   kind 0: BSL  Vd = Vn ^ (Vd & (Vn ^ Vm))
        //   kind 1: BIF  Vd = Vd ^ (~Vm & (Vd ^ Vn))
        //   kind 2: BIT  Vd = Vd ^ (Vm & (Vd ^ Vn))
        // ------------------------------------------------------------------
        void AArch64ExtraSemantics::bsl_s(triton::arch::Instruction& inst, triton::uint32 kind) {
          auto& dst = inst.operands[0];
          auto& src1 = inst.operands[1];
          auto& src2 = inst.operands[2];
          auto opd = this->vectorAst(inst, dst);
          auto opn = this->vectorAst(inst, src1);
          auto opm = this->vectorAst(inst, src2);
          triton::ast::SharedAbstractNode node;
          if (kind == 0) {
            auto nd = this->astCtxt->bvxor(opn, opm);
            node = this->astCtxt->bvxor(opn, this->astCtxt->bvand(opd, nd));
          }
          else if (kind == 1) {
            auto dn = this->astCtxt->bvxor(opd, opn);
            node = this->astCtxt->bvxor(opd, this->astCtxt->bvand(this->astCtxt->bvnot(opm), dn));
          }
          else {
            auto dn = this->astCtxt->bvxor(opd, opn);
            node = this->astCtxt->bvxor(opd, this->astCtxt->bvand(opm, dn));
          }
          bool tainted = this->sem->taintEngine->isTainted(dst) |
                         this->sem->taintEngine->isTainted(src1) |
                         this->sem->taintEngine->isTainted(src2);
          this->commit(inst, dst, node, "BSL/BIF/BIT (extra) operation", tainted);
        }


        bool AArch64ExtraSemantics::buildSemantics(triton::arch::Instruction& inst) {
          switch (inst.getType()) {
            case ID_INS_DUP:    this->dup_s(inst); return true;
            case ID_INS_SHL:    this->shl_s(inst); return true;
            case ID_INS_USHR:   this->ushr_s(inst); return true;
            case ID_INS_XTN2:   this->xtn2_s(inst); return true;
            case ID_INS_USHLL:  this->ushll_s(inst, false); return true;
            case ID_INS_USHLL2: this->ushll_s(inst, true); return true;
            case ID_INS_EXT:    this->ext_s(inst); return true;
            case ID_INS_REV64:  this->rev64_s(inst); return true;
            case ID_INS_CMEQ:   this->cmeq_s(inst); return true;
            case ID_INS_MLA:    this->mla_s(inst); return true;
            case ID_INS_USHL:   this->ushl_s(inst); return true;
            case ID_INS_MVNI:   this->mvni_s(inst); return true;
            case ID_INS_BSL:    this->bsl_s(inst, 0); return true;
            case ID_INS_BIF:    this->bsl_s(inst, 1); return true;
            case ID_INS_BIT:    this->bsl_s(inst, 2); return true;
            default: return false;
          }
        }

      }; /* aarch64 namespace */
    }; /* arm namespace */
  }; /* arch namespace */
}; /* triton namespace */
