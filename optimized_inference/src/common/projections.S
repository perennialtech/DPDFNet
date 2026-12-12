/* SysV W7A8 projections. Each packed vector covers four inputs for eight
 * outputs. AVX2's signed pair sums fit i16 (2 * 254 * 63 = 32004), so VNNI
 * can replace the entire integer reduction without changing rounding. */
.intel_syntax noprefix
.text

.macro begin name
    .p2align 5
    .globl \name
#ifdef __ELF__
    .hidden \name
    .type \name,@function
#endif
\name:
    .cfi_startproc
.endm

.macro finish name
    vzeroupper
    ret
    .cfi_endproc
#ifdef __ELF__
    .size \name,.-\name
#endif
.endm

.macro zero8
    .irp n,0,1,2,3,4,5,6,7
        vpxor ymm\n, ymm\n, ymm\n
    .endr
.endm

.macro ones
    mov eax, 0x00010001
    vmovd xmm8, eax
    vpbroadcastd ymm8, xmm8
.endm

/* One activation broadcast in ymm9. Issue four independent multiplies
 * before reducing them to keep the AVX2 dependency chains apart. */
.macro dot4 vnni, offset, stride, a, b, c, d
.if \vnni
    .irp n,\a,\b,\c,\d
        {vex} vpdpbusd ymm\n, ymm9, [rsi+\offset+\stride*\n]
    .endr
.else
    vpmaddubsw ymm10, ymm9, [rsi+\offset+\stride*\a]
    vpmaddubsw ymm11, ymm9, [rsi+\offset+\stride*\b]
    vpmaddubsw ymm12, ymm9, [rsi+\offset+\stride*\c]
    vpmaddubsw ymm13, ymm9, [rsi+\offset+\stride*\d]
    vpmaddwd ymm10, ymm10, ymm8
    vpaddd ymm\a, ymm\a, ymm10
    vpmaddwd ymm11, ymm11, ymm8
    vpaddd ymm\b, ymm\b, ymm11
    vpmaddwd ymm12, ymm12, ymm8
    vpaddd ymm\c, ymm\c, ymm12
    vpmaddwd ymm13, ymm13, ymm8
    vpaddd ymm\d, ymm\d, ymm13
.endif
.endm

.macro dot64 name, vnni
    begin \name
    zero8
    ones
    .set k, 0
    .rept 16
        vpbroadcastd ymm9, DWORD PTR [rdi+k]
        dot4 \vnni, k*8, 512, 0,1,2,3
        dot4 \vnni, k*8, 512, 4,5,6,7
        .set k, k+4
    .endr
    .irp n,0,1,2,3,4,5,6,7
        vmovdqu [rdx+32*\n], ymm\n
    .endr
    finish \name
.endm

/* Four rows share the two weight tiles in ymm9 and ymm10. */
.macro accumulate vnni, dst, activation, weight
.if \vnni
    {vex} vpdpbusd \dst, \activation, \weight
.else
    vpmaddubsw ymm11, \activation, \weight
    vpmaddwd ymm11, ymm11, ymm8
    vpaddd \dst, \dst, ymm11
.endif
.endm

.macro pair_row row, left, right
    mov eax, DWORD PTR [rdi+112+4*\row]
    neg eax
    vmovd xmm12, eax
    vpbroadcastd ymm12, xmm12
    vbroadcastss ymm14, DWORD PTR [rdi+96+4*\row]
    vpmulld ymm13, ymm8, ymm12
    vpaddd \left, \left, ymm13
    vcvtdq2ps \left, \left
    vmulps ymm15, ymm14, ymm10
    vfmadd213ps \left, ymm15, [rcx]
    vmovups [r8], \left
    vpmulld ymm13, ymm9, ymm12
    vpaddd \right, \right, ymm13
    vcvtdq2ps \right, \right
    vmulps ymm15, ymm14, ymm11
    vfmadd213ps \right, ymm15, [rdx]
    vmovups [r9], \right
.if \row < 3
    add r8, r10
    add r9, r10
.endif
.endm

.macro pair64 name, vnni, fused, rows
    begin \name
.if \fused
    /* rdi points to dpdf_pair_fused_args. */
    mov rcx, [rdi]
    mov rsi, [rdi+8]
    mov rdx, [rdi+16]
.endif
    ones
    zero8
    .set k, 0
    .rept 16
        vmovdqu ymm9, [rsi+k*8]
        vmovdqu ymm10, [rdx+k*8]
        vpbroadcastd ymm12, DWORD PTR [\rows+k]
        vpbroadcastd ymm13, DWORD PTR [\rows+k+64]
        vpbroadcastd ymm14, DWORD PTR [\rows+k+128]
        vpbroadcastd ymm15, DWORD PTR [\rows+k+192]
        accumulate \vnni, ymm0, ymm12, ymm9
        accumulate \vnni, ymm1, ymm13, ymm9
        accumulate \vnni, ymm2, ymm14, ymm9
        accumulate \vnni, ymm3, ymm15, ymm9
        accumulate \vnni, ymm4, ymm12, ymm10
        accumulate \vnni, ymm5, ymm13, ymm10
        accumulate \vnni, ymm6, ymm14, ymm10
        accumulate \vnni, ymm7, ymm15, ymm10
        .set k, k+4
    .endr
.if \fused
    .irp n,8,9,10,11
        mov rax, [rdi+24+8*(\n-8)]
        vmovdqu ymm\n, [rax]
    .endr
    mov rcx, [rdi+56]
    mov rdx, [rdi+64]
    mov r8, [rdi+72]
    mov r9, [rdi+80]
    mov r10, [rdi+88]
    pair_row 0, ymm0, ymm4
    pair_row 1, ymm1, ymm5
    pair_row 2, ymm2, ymm6
    pair_row 3, ymm3, ymm7
.else
    .irp n,0,1,2,3,4,5,6,7
        vmovdqu [rcx+32*\n], ymm\n
    .endr
.endif
    finish \name
.endm

/* Two passes of twelve independent accumulators hide VPDPBUSD latency.
 * -zp and each weight sum fit a signed word. A zero high multiplier
 * word discards the sign extension of the sum in VPMADDWD. */
.macro affine64 name, vnni
    begin \name
    vmovd r10d, xmm0
    mov eax, DWORD PTR [rsp+8]
    neg eax
    and eax, 0xffff
    mov r11d, 0x00010001
    .irp base,0,12
        vmovd xmm15, eax
        vpbroadcastd ymm15, xmm15
        vmovd xmm14, r11d
        vpbroadcastd ymm14, xmm14
        .irp n,0,1,2,3,4,5,6,7,8,9,10,11
            vpmaddwd ymm\n, ymm15, [rdx+32*(\base+\n)]
        .endr
        .set k, 0
        .rept 16
            vpbroadcastd ymm12, DWORD PTR [rdi+k]
            .irp n,0,1,2,3,4,5,6,7,8,9,10,11
            .if \vnni
                {vex} vpdpbusd ymm\n, ymm12, [rsi+k*8+512*(\base+\n)]
            .else
                vpmaddubsw ymm13, ymm12, [rsi+k*8+512*(\base+\n)]
                vpmaddwd ymm13, ymm13, ymm14
                vpaddd ymm\n, ymm\n, ymm13
            .endif
            .endr
            .set k, k+4
        .endr
        vmovd xmm15, r10d
        vbroadcastss ymm15, xmm15
        .irp n,0,1,2,3,4,5,6,7,8,9,10,11
            vcvtdq2ps ymm\n, ymm\n
            vmulps ymm13, ymm15, [rcx+32*(\base+\n)]
            vfmadd213ps ymm\n, ymm13, [r8+32*(\base+\n)]
            vmovups [r9+32*(\base+\n)], ymm\n
        .endr
    .endr
    finish \name
.endm

.macro affine256 name, vnni
    begin \name
    vbroadcastss ymm15, xmm0
    mov eax, DWORD PTR [rsp+8]
    neg eax
    vmovd xmm14, eax
    vpbroadcastd ymm14, xmm14
    mov r10d, DWORD PTR [rsp+16]
    ones
    .p2align 5
1:
    zero8
    xor r11d, r11d
    .p2align 5
2:
    vpbroadcastd ymm9, DWORD PTR [rdi+r11]
    dot4 \vnni, r11*8, 2048, 0,1,2,3
    dot4 \vnni, r11*8, 2048, 4,5,6,7
    add r11d, 4
    cmp r11d, 256
    jb 2b
    .irp n,0,1,2,3,4,5,6,7
        vpmulld ymm9, ymm14, [rdx+32*\n]
        vpaddd ymm\n, ymm\n, ymm9
        vcvtdq2ps ymm\n, ymm\n
        vmulps ymm9, ymm15, [rcx+32*\n]
        vfmadd213ps ymm\n, ymm9, [r8+32*\n]
        vmovups [r9+32*\n], ymm\n
    .endr
    add rsi, 16384
    add rdx, 256
    add rcx, 256
    add r8, 256
    add r9, 256
    dec r10d
    jnz 1b
    finish \name
.endm

dot64 dpdf_qdot64_fixed_avx2, 0
pair64 dpdf_qdot4pair64_avx2, 0, 0, rdi
pair64 dpdf_qaffine4pair64_fused_avx2, 0, 1, rcx
affine64 dpdf_qaffine64_fused_avx2, 0
#if DPDF_MODEL_SIZE == 2
affine256 dpdf_qaffine256_fused_avx2, 0
#endif
#ifdef DPDF_HAS_AVX_VNNI
dot64 dpdf_qdot64_fixed_vnni, 1
pair64 dpdf_qdot4pair64_vnni, 1, 0, rdi
pair64 dpdf_qaffine4pair64_fused_vnni, 1, 1, rcx
affine64 dpdf_qaffine64_fused_vnni, 1
#if DPDF_MODEL_SIZE == 2
affine256 dpdf_qaffine256_fused_vnni, 1
#endif
#endif
#ifdef __ELF__
.section .note.GNU-stack,"",@progbits
#endif
