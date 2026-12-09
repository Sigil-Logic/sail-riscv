// =======================================================================================
// This Sail RISC-V architecture model, comprising all files and
// directories except where otherwise noted is subject the BSD
// two-clause license in the LICENSE file.
//
// SPDX-License-Identifier: BSD-2-Clause
// =======================================================================================

// Zvt (the RISC-V Vector Matrix Extension, VME): implementation parameters.
//
// The specification is src/unpriv/zvt.adoc in riscv/riscv-isa-manual at commit
// 0ea90b9437f0f859a472b51eee81adb0769b61e8 (CC-BY-4.0), cited as [VME]; [V] is
// src/unpriv/vector-common.adoc at the same commit.  Where [VME] leaves a
// choice open, or is silent, the comments say which choice this model makes.
//
// Sail: this model was written and tested with Sail release 0.20.3, and is
// built with rems-project/sail commit 996bda46dbda6fdf1290fa2ffb01a3eac7536746
// (branch sail2, after 0.20.3).  The base model is riscv/sail-riscv at
// commit dc286e66aecf4f6cc2dd6b2716be1067d1664f99.

// TE, the tile edge, and tilebits, one physical tile, are declared in
// core/zvt_te.sail: like VLEN, a configured type-level parameter with a global
// constraint must be in scope in every module.

// The tile tail policy, fixed per configuration.  [VME] lets a tile tail
// element be either left undisturbed or overwritten with all 1s.  The choice
// applies to the elements of the instruction's TEW, both when a tile load
// completes and when it traps.
enum ZvtTileTail = {
  ZvtTileTail_Undisturbed,
  ZvtTileTail_Ones,
}
let zvt_tile_tail : ZvtTileTail = config extensions.Zvt.tile_tail

// The exception a misaligned tile load or store raises, fixed per
// configuration.  [VME] (Load/Store Tile Subset to Memory): "Misaligned
// element addresses raise either a load/store address-misaligned exception or
// a load/store access-fault exception."  Unlike V, a misaligned Zvt access
// never proceeds, so this does not use the global vector misaligned policy.
enum ZvtMisalignedException = {
  ZvtMisaligned_AlignmentException,
  ZvtMisaligned_AccessFault,
}
let zvt_misaligned_exception : ZvtMisalignedException = config extensions.Zvt.misaligned_exception
