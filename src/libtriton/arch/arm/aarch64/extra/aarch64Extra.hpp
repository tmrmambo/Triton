//! \file
/*
**  Copyright (C) - Triton
**
**  This program is under the terms of the Apache License 2.0.
*/

#ifndef TRITON_AARCH64_EXTRA_SEMANTICS_H
#define TRITON_AARCH64_EXTRA_SEMANTICS_H

#include <vector>

#include <triton/aarch64Semantics.hpp>
#include <triton/archEnums.hpp>
#include <triton/astContext.hpp>
#include <triton/instruction.hpp>



//! The Triton namespace
namespace triton {
/*!
 *  \addtogroup triton
 *  @{
 */

  //! The Architecture namespace
  namespace arch {
/*!
 *  \ingroup triton
 *  \addtogroup arch
 *  @{
 */

    //! The ARM namespace
    namespace arm {
/*!
 *  \ingroup arch
 *  \addtogroup arm
 *  @{
 */

      //! The aarch64 namespace
      namespace aarch64 {
/*!
 *  \ingroup arm
 *  \addtogroup aarch64
 *  @{
 */

        /*! \class AArch64ExtraSemantics
            \brief Extra AArch64 SIMD&FP semantics living outside the legacy
            AArch64Semantics switch (arch/arm/aarch64/extra/).  These handlers
            cover NEON instructions missing from the upstream semantics and are
            dispatched from AArch64Semantics::buildSemantics() default branch. */
        class AArch64ExtraSemantics {
          private:
            //! Parent semantics object (friend grants access to engines/helpers)
            AArch64Semantics* sem;

            //! The AST Context API
            triton::ast::SharedAstContext astCtxt;

            //! Arrangement metadata: number of lanes and bits per lane.
            bool vasInfo(triton::arch::arm::vas_e vas, triton::uint32& lanes, triton::uint32& laneBits) const;

            //! Extract lane `idx` (0 = least significant) from a node.
            triton::ast::SharedAbstractNode laneOf(const triton::ast::SharedAbstractNode& node,
                                                   triton::uint32 laneBits, triton::uint32 idx) const;

            //! Concatenate lanes low -> high.
            triton::ast::SharedAbstractNode concatLanes(const std::vector<triton::ast::SharedAbstractNode>& lanes) const;

            //! Zero-extend / truncate a vector view result to the full 128-bit register.
            triton::ast::SharedAbstractNode fitVector(const triton::ast::SharedAbstractNode& node,
                                                      triton::uint32 viewBits) const;

            //! Full 128-bit value of a vector register operand.
            triton::ast::SharedAbstractNode vectorAst(triton::arch::Instruction& inst,
                                                      triton::arch::OperandWrapper& op) const;

            //! Read the low laneBits of an immediate operand.
            triton::ast::SharedAbstractNode immLane(triton::arch::Instruction& inst,
                                                    triton::arch::OperandWrapper& op,
                                                    triton::uint32 laneBits) const;

            //! Common epilogue: create symbolic expression, propagate taint, update PC.
            void commit(triton::arch::Instruction& inst, triton::arch::OperandWrapper& dst,
                        const triton::ast::SharedAbstractNode& node, const std::string& comment,
                        bool tainted);

            //! Individual instruction handlers.
            void dup_s(triton::arch::Instruction& inst);
            void shl_s(triton::arch::Instruction& inst);
            void ushr_s(triton::arch::Instruction& inst);
            void xtn2_s(triton::arch::Instruction& inst);
            void ushll_s(triton::arch::Instruction& inst, bool upper);
            void ext_s(triton::arch::Instruction& inst);
            void rev64_s(triton::arch::Instruction& inst);
            void cmeq_s(triton::arch::Instruction& inst);
            void mla_s(triton::arch::Instruction& inst);
            void ushl_s(triton::arch::Instruction& inst);
            void mvni_s(triton::arch::Instruction& inst);
            void bsl_s(triton::arch::Instruction& inst, triton::uint32 kind);

          public:
            //! Constructor.
            explicit AArch64ExtraSemantics(AArch64Semantics* sem);

            //! Build the semantics if the opcode belongs to the extra set.
            //! Returns true if the opcode was handled (even if it produced
            //! FAULT_UD for an unsupported operand form), false otherwise.
            bool buildSemantics(triton::arch::Instruction& inst);
        };

/*! @} End of aarch64 namespace */
      };
/*! @} End of arm namespace */
    };
/*! @} End of arch namespace */
  };
/*! @} End of triton namespace */
};

#endif /* TRITON_AARCH64_EXTRA_SEMANTICS_H */
