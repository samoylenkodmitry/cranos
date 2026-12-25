/*
 * Standalone offline SPIR-V -> NVIDIA Turing/Ampere/Ada/Hopper/Blackwell
 * SPH + SASS compiler powered by Mesa NAK (no LLVM, no libclc, no Vulkan ICD).
 *
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "compiler/spirv/spirv.h"
#include "nouveau/compiler/nak.h"
#include "nouveau/headers/nv_device_info.h"
#include "util/ralloc.h"

#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static uint16_t
sm_to_eng3d(unsigned sm)
{
   switch (sm) {
   case 75:  return 0xC597; /* TURING_A */
   case 80:  return 0xC697; /* AMPERE_A */
   case 86:  return 0xC797; /* AMPERE_B */
   case 89:  return 0xC997; /* ADA_A */
   case 90:  return 0xCB97; /* HOPPER_A */
   case 100: return 0xCD97; /* BLACKWELL_A */
   case 120: return 0xCE97; /* BLACKWELL_B */
   default:  return 0;
   }
}

static uint16_t
sm_to_compute(unsigned sm)
{
   switch (sm) {
   case 75:  return 0xC5C0; /* TURING_COMPUTE_A */
   case 80:  return 0xC6C0; /* AMPERE_COMPUTE_A */
   case 86:  return 0xC7C0; /* AMPERE_COMPUTE_B */
   case 89:  return 0xC9C0; /* ADA_COMPUTE_A */
   case 90:  return 0xCBC0; /* HOPPER_COMPUTE_A */
   case 100: return 0xCDC0; /* BLACKWELL_COMPUTE_A */
   case 120: return 0xCEC0; /* BLACKWELL_COMPUTE_B */
   default:  return 0;
   }
}

static mesa_shader_stage
parse_stage(const char *s)
{
   if (!strcmp(s, "vs") || !strcmp(s, "vert") || !strcmp(s, "vertex"))
      return MESA_SHADER_VERTEX;
   if (!strcmp(s, "fs") || !strcmp(s, "frag") || !strcmp(s, "fragment"))
      return MESA_SHADER_FRAGMENT;
   if (!strcmp(s, "cs") || !strcmp(s, "comp") || !strcmp(s, "compute"))
      return MESA_SHADER_COMPUTE;
   return MESA_SHADER_NONE;
}

static const char *
stage_name(mesa_shader_stage st)
{
   switch (st) {
   case MESA_SHADER_VERTEX:   return "vs";
   case MESA_SHADER_FRAGMENT: return "fs";
   case MESA_SHADER_COMPUTE:  return "cs";
   default:                   return "unknown";
   }
}

/*
 * CranOS binding model for WGSL/SPIR-V -> Turing (0xC597) hardware execution:
 *   cbuf[0]: shader constant_data (nir->constant_data) when constant_data_size > 0
 *   cbuf[1]: push constants (if any)
 *   cbuf[2 + set * 3 + binding]: UBOs in groups 0..3 (slots 2..13)
 *   cbuf[14]: texture dimensions table, 16 B per slot: uvec4(width, height, depth, levels)
 *   cbuf[15]: SSBO descriptor table, 16 B per slot (set * 8 + binding): { u64 va, u32 size, u32 pad }
 *   Textures/samplers: bindless 32-bit handle packed as tic_idx | (tsc_idx << 20),
 *     where tic_idx = set * 16 + binding and tsc_idx = set * 16 + binding.
 */
static nir_def *
load_ssbo_base_va(nir_builder *b, nir_def *slot)
{
   nir_def *off = nir_ishl_imm(b, slot, 4);
   return nir_ldc_nv(b, 1, 64, nir_imm_int(b, 15), off, .align_mul = 16, .align_offset = 0);
}

static bool
lower_cranos_descriptors(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   (void)data;
   switch (intrin->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      unsigned set = nir_intrinsic_desc_set(intrin);
      unsigned binding = nir_intrinsic_binding(intrin);
      unsigned dtype = (unsigned)nir_intrinsic_desc_type(intrin);
      bool is_ssbo = (dtype == 7u || dtype == 9u);
      unsigned slot = is_ssbo ? ((set * 8u + binding) & 0x3Fu)
                              : ((2u + set * 3u + binding) % 14u);
      b->cursor = nir_before_instr(&intrin->instr);
      nir_def *idx = nir_imm_int(b, slot);
      if (intrin->def.num_components == 2) {
         nir_def *vec = nir_vec2(b, idx, nir_imm_int(b, 0));
         nir_def_rewrite_uses(&intrin->def, vec);
      } else {
         nir_def_rewrite_uses(&intrin->def, idx);
      }
      nir_instr_remove(&intrin->instr);
      return true;
   }
   case nir_intrinsic_vulkan_resource_reindex: {
      b->cursor = nir_before_instr(&intrin->instr);
      nir_def *base = nir_channel(b, intrin->src[0].ssa, 0);
      nir_def *sum = nir_iadd(b, base, intrin->src[1].ssa);
      if (intrin->def.num_components == 2)
         nir_def_rewrite_uses(&intrin->def, nir_vec2(b, sum, nir_imm_int(b, 0)));
      else
         nir_def_rewrite_uses(&intrin->def, sum);
      nir_instr_remove(&intrin->instr);
      return true;
   }
   case nir_intrinsic_load_vulkan_descriptor: {
      nir_def_rewrite_uses(&intrin->def, intrin->src[0].ssa);
      nir_instr_remove(&intrin->instr);
      return true;
   }
   case nir_intrinsic_load_ubo: {
      b->cursor = nir_before_instr(&intrin->instr);
      nir_def *index = nir_channel(b, intrin->src[0].ssa, 0);
      nir_def *offset = intrin->src[1].ssa;
      nir_def *val = nir_ldc_nv(b, intrin->num_components, intrin->def.bit_size,
                                index, offset,
                                .access = nir_intrinsic_access(intrin),
                                .align_mul = nir_intrinsic_align_mul(intrin),
                                .align_offset = nir_intrinsic_align_offset(intrin));
      nir_def_rewrite_uses(&intrin->def, val);
      nir_instr_remove(&intrin->instr);
      return true;
   }
   case nir_intrinsic_load_ssbo: {
      b->cursor = nir_before_instr(&intrin->instr);
      nir_def *slot = nir_channel(b, intrin->src[0].ssa, 0);
      nir_def *addr = nir_iadd(b, load_ssbo_base_va(b, slot), nir_u2u64(b, intrin->src[1].ssa));
      nir_def *val = nir_load_global(b, intrin->num_components, intrin->def.bit_size, addr,
                                     .access = nir_intrinsic_access(intrin),
                                     .align_mul = nir_intrinsic_align_mul(intrin),
                                     .align_offset = nir_intrinsic_align_offset(intrin));
      nir_def_rewrite_uses(&intrin->def, val);
      nir_instr_remove(&intrin->instr);
      return true;
   }
   case nir_intrinsic_store_ssbo: {
      b->cursor = nir_before_instr(&intrin->instr);
      nir_def *slot = nir_channel(b, intrin->src[1].ssa, 0);
      nir_def *addr = nir_iadd(b, load_ssbo_base_va(b, slot), nir_u2u64(b, intrin->src[2].ssa));
      nir_store_global(b, intrin->src[0].ssa, addr,
                       .write_mask = nir_intrinsic_write_mask(intrin),
                       .access = nir_intrinsic_access(intrin),
                       .align_mul = nir_intrinsic_align_mul(intrin),
                       .align_offset = nir_intrinsic_align_offset(intrin));
      nir_instr_remove(&intrin->instr);
      return true;
   }
   case nir_intrinsic_get_ssbo_size: {
      b->cursor = nir_before_instr(&intrin->instr);
      nir_def *slot = nir_channel(b, intrin->src[0].ssa, 0);
      nir_def *off = nir_iadd_imm(b, nir_ishl_imm(b, slot, 4), 8);
      nir_def *sz = nir_ldc_nv(b, 1, 32, nir_imm_int(b, 15), off, .align_mul = 4, .align_offset = 0);
      nir_def_rewrite_uses(&intrin->def, sz);
      nir_instr_remove(&intrin->instr);
      return true;
   }
   case nir_intrinsic_load_push_constant: {
      b->cursor = nir_before_instr(&intrin->instr);
      nir_def *offset = nir_iadd_imm(b, intrin->src[0].ssa, nir_intrinsic_base(intrin));
      nir_def *val = nir_ldc_nv(b, intrin->num_components, intrin->def.bit_size,
                                nir_imm_int(b, 1), offset,
                                .align_mul = nir_intrinsic_align_mul(intrin),
                                .align_offset = nir_intrinsic_align_offset(intrin));
      nir_def_rewrite_uses(&intrin->def, val);
      nir_instr_remove(&intrin->instr);
      return true;
   }
   case nir_intrinsic_load_base_global_invocation_id:
   case nir_intrinsic_load_base_workgroup_id: {
      b->cursor = nir_before_instr(&intrin->instr);
      nir_def *zero = nir_imm_zero(b, intrin->def.num_components, intrin->def.bit_size);
      nir_def_rewrite_uses(&intrin->def, zero);
      nir_instr_remove(&intrin->instr);
      return true;
   }
   case nir_intrinsic_load_constant: {
      b->cursor = nir_before_instr(&intrin->instr);
      nir_def *offset = nir_iadd_imm(b, intrin->src[0].ssa, nir_intrinsic_base(intrin));
      nir_def *val = nir_ldc_nv(b, intrin->num_components, intrin->def.bit_size,
                                nir_imm_int(b, 0), offset,
                                .align_mul = nir_intrinsic_align_mul(intrin),
                                .align_offset = nir_intrinsic_align_offset(intrin));
      nir_def_rewrite_uses(&intrin->def, val);
      nir_instr_remove(&intrin->instr);
      return true;
   }
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_base_instance:
   case nir_intrinsic_load_draw_id: {
      b->cursor = nir_before_instr(&intrin->instr);
      nir_def_rewrite_uses(&intrin->def, nir_imm_int(b, 0));
      nir_instr_remove(&intrin->instr);
      return true;
   }
   default:
      return false;
   }
}

static bool
lower_cranos_tex(nir_builder *b, nir_tex_instr *tex, void *data)
{
   (void)data;
   int tex_deref_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   int samp_deref_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (tex_deref_idx < 0 && samp_deref_idx < 0)
      return false;

   uint32_t tic_idx = tex->texture_index;
   uint32_t tsc_idx = tex->sampler_index;
   if (tex_deref_idx >= 0) {
      nir_deref_instr *d = nir_src_as_deref(tex->src[tex_deref_idx].src);
      nir_variable *v = d ? nir_deref_instr_get_variable(d) : NULL;
      if (v)
         tic_idx = v->data.descriptor_set * 16u + v->data.binding;
      nir_tex_instr_remove_src(tex, tex_deref_idx);
   }
   samp_deref_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (samp_deref_idx >= 0) {
      nir_deref_instr *d = nir_src_as_deref(tex->src[samp_deref_idx].src);
      nir_variable *v = d ? nir_deref_instr_get_variable(d) : NULL;
      if (v)
         tsc_idx = v->data.descriptor_set * 16u + v->data.binding;
      nir_tex_instr_remove_src(tex, samp_deref_idx);
   }

   b->cursor = nir_before_instr(&tex->instr);
   uint32_t packed = (tic_idx & 0xFFFFFu) | ((tsc_idx & 0xFFFu) << 20);
   nir_tex_instr_add_src(tex, nir_tex_src_texture_handle, nir_imm_int(b, packed));
   return true;
}

static bool
write_all(const char *path, const void *buf, size_t len)
{
   FILE *f = fopen(path, "wb");
   if (!f) {
      fprintf(stderr, "error: fopen(%s): %s\n", path, strerror(errno));
      return false;
   }
   bool ok = (len == 0) || (fwrite(buf, 1, len, f) == len);
   if (fclose(f) != 0)
      ok = false;
   return ok;
}

static bool
write_rust(const char *path, const char *prefix, const struct nak_shader_bin *bin,
           const uint8_t *const_data, uint32_t const_size, uint32_t hdr_words)
{
   FILE *f = fopen(path, "w");
   if (!f) {
      fprintf(stderr, "error: fopen(%s): %s\n", path, strerror(errno));
      return false;
   }
   fprintf(f, "// Generated by cranos-nak-compile (Mesa NAK sm_%u, stage=%s)\n",
           bin->info.sm, stage_name(bin->info.stage));
   fprintf(f, "pub const %s_SM: u32 = %u;\n", prefix, bin->info.sm);
   fprintf(f, "pub const %s_NUM_GPRS: u32 = %u;\n", prefix, bin->info.num_gprs);
   fprintf(f, "pub const %s_SLM_SIZE: u32 = %u;\n", prefix, bin->info.slm_size);
   fprintf(f, "pub const %s_NUM_INSTRS: u32 = %u;\n", prefix, bin->info.num_instrs);
   fprintf(f, "pub const %s_HDR: [u32; %u] = [\n", prefix, hdr_words);
   for (uint32_t i = 0; i < hdr_words; i++) {
      if (i % 4 == 0) fprintf(f, "   ");
      fprintf(f, " 0x%08X,", bin->info.hdr[i]);
      if (i % 4 == 3 || i + 1 == hdr_words) fprintf(f, "\n");
   }
   fprintf(f, "];\n");
   const uint8_t *code = (const uint8_t *)bin->code;
   fprintf(f, "pub const %s_CODE: &[u8] = &[\n", prefix);
   for (uint32_t i = 0; i < bin->code_size; i++) {
      if (i % 16 == 0) fprintf(f, "   ");
      fprintf(f, " 0x%02X,", code[i]);
      if (i % 16 == 15 || i + 1 == bin->code_size) fprintf(f, "\n");
   }
   fprintf(f, "];\n");
   fprintf(f, "pub const %s_CONST_DATA: &[u8] = &[", prefix);
   for (uint32_t i = 0; i < const_size; i++) {
      if (i % 16 == 0) fprintf(f, "\n   ");
      fprintf(f, " 0x%02X,", const_data[i]);
   }
   if (const_size > 0) fprintf(f, "\n");
   fprintf(f, "];\n");
   return fclose(f) == 0;
}

static uint64_t
fnv1a64_step(uint64_t h, const uint8_t *data, size_t len)
{
   for (size_t i = 0; i < len; i++) {
      h ^= (uint64_t)data[i];
      h *= 0x00000100000001B3ull;
   }
   return h;
}

static uint64_t
compute_compiler_id(void)
{
   uint64_t h = 0xCBF29CE484222325ull;
   FILE *f = fopen("/proc/self/exe", "rb");
   if (f) {
      uint8_t buf[4096];
      size_t n;
      while ((n = fread(buf, 1, sizeof(buf), f)) > 0)
         h = fnv1a64_step(h, buf, n);
      fclose(f);
      return h ? h : 1ull;
   }
   static const char fallback[] = "cranos-nak-compile-v1";
   h = fnv1a64_step(h, (const uint8_t *)fallback, sizeof(fallback) - 1);
   return h ? h : 1ull;
}

int
main(int argc, char **argv)
{
   unsigned sm = 75;
   const char *stage_str = NULL;
   const char *entry = "main";
   const char *out_bin = NULL;
   const char *out_crnv = NULL;
   const char *out_rust = NULL;
   const char *rust_prefix = "SHADER";
   bool dump_asm = false;
   bool print_nir = false;
   bool print_compiler_id = false;
   const uint64_t compiler_id = compute_compiler_id();

   static const struct option opts[] = {
      { "sm",                required_argument, 0, 'm' },
      { "stage",             required_argument, 0, 's' },
      { "entry",             required_argument, 0, 'e' },
      { "out",               required_argument, 0, 'o' },
      { "crnv",              required_argument, 0, 'c' },
      { "rust",              required_argument, 0, 'r' },
      { "name",              required_argument, 0, 'n' },
      { "asm",               no_argument,       0, 'a' },
      { "nir",               no_argument,       0, 'i' },
      { "print-compiler-id", no_argument,       0, 256 },
      { 0, 0, 0, 0 },
   };

   int ch;
   while ((ch = getopt_long(argc, argv, "m:s:e:o:c:r:n:ai", opts, NULL)) != -1) {
      switch (ch) {
      case 'm': {
         char *end = NULL;
         unsigned long parsed = strtoul(optarg, &end, 10);
         if (!optarg[0] || *end != '\0' || parsed > 255ul) {
            fprintf(stderr, "error: invalid --sm '%s'\n", optarg);
            return 2;
         }
         sm = (unsigned)parsed;
         break;
      }
      case 's': stage_str = optarg; break;
      case 'e': entry = optarg; break;
      case 'o': out_bin = optarg; break;
      case 'c': out_crnv = optarg; break;
      case 'r': out_rust = optarg; break;
      case 'n': rust_prefix = optarg; break;
      case 'a': dump_asm = true; break;
      case 'i': print_nir = true; break;
      case 256: print_compiler_id = true; break;
      default:
         fprintf(stderr, "usage: %s --stage vs|fs|cs [--sm 75] [--entry main] [--out file.bin] [--crnv file.crnv] [--rust file.rs --name PREFIX] [--asm] [--nir] [--print-compiler-id] input.spv\n", argv[0]);
         return 2;
      }
   }

   if (print_compiler_id) {
      printf("0x%016llx\n", (unsigned long long)compiler_id);
      return 0;
   }

   if (optind >= argc || !stage_str) {
      fprintf(stderr, "error: --stage and input.spv are required\n");
      return 2;
   }

   mesa_shader_stage stage = parse_stage(stage_str);
   if (stage == MESA_SHADER_NONE) {
      fprintf(stderr, "error: unknown stage '%s'\n", stage_str);
      return 2;
   }

   const char *in_path = argv[optind];
   struct stat st;
   if (stat(in_path, &st) != 0 || st.st_size <= 0 || (st.st_size % 4) != 0) {
      fprintf(stderr, "error: invalid SPIR-V file '%s'\n", in_path);
      return 1;
   }
   size_t spv_bytes = (size_t)st.st_size;
   uint32_t *spv_words = malloc(spv_bytes);
   if (!spv_words)
      return 1;
   FILE *fi = fopen(in_path, "rb");
   if (!fi || fread(spv_words, 1, spv_bytes, fi) != spv_bytes) {
      fprintf(stderr, "error: failed to read '%s'\n", in_path);
      free(spv_words);
      if (fi) fclose(fi);
      return 1;
   }
   fclose(fi);

   if (spv_words[0] != SpvMagicNumber) {
      fprintf(stderr, "error: bad SPIR-V magic 0x%08x\n", spv_words[0]);
      free(spv_words);
      return 1;
   }

   struct nv_device_info dev;
   memset(&dev, 0, sizeof(dev));
   dev.type = NV_DEVICE_TYPE_DIS;
   dev.sm = (uint8_t)sm;
   dev.cls_eng3d = sm_to_eng3d(sm);
   dev.cls_compute = sm_to_compute(sm);
   if (!dev.cls_eng3d || !dev.cls_compute) {
      fprintf(stderr, "error: unsupported NVIDIA SM target '%u'\n", sm);
      free(spv_words);
      return 2;
   }
   dev.cls_copy = 0xC5B5;
   dev.max_warps_per_mp = (sm == 75) ? 32 : 48;
   dev.mp_per_tpc = 2;
   dev.tpc_count = 18;
   dev.gpc_count = 3;
   dev.max_smem_per_wg_kB = 48;

   glsl_type_singleton_init_or_ref();
   struct nak_compiler *nak = nak_compiler_create(&dev);
   if (!nak) {
      fprintf(stderr, "error: nak_compiler_create(sm=%u) failed\n", sm);
      free(spv_words);
      return 1;
   }

   struct spirv_to_nir_options spirv_opts = {
      .environment = NIR_SPIRV_VULKAN,
      .ubo_addr_format = nir_address_format_32bit_index_offset,
      .ssbo_addr_format = nir_address_format_32bit_index_offset,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_32bit_offset,
      .shared_addr_format = nir_address_format_32bit_offset,
   };

   nir_shader *nir = spirv_to_nir(spv_words, spv_bytes / 4, NULL, 0,
                                  stage, entry, &spirv_opts,
                                  nak_nir_options(nak));
   free(spv_words);
   if (!nir) {
      fprintf(stderr, "error: spirv_to_nir failed\n");
      nak_compiler_destroy(nak);
      glsl_type_singleton_decref();
      return 1;
   }

   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_deref);
   nir_remove_non_entrypoints(nir);
   NIR_PASS(_, nir, nir_lower_variable_initializers, ~0);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_split_per_member_structs);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out | nir_var_system_value, NULL);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   if (stage == MESA_SHADER_COMPUTE) {
      nir_lower_compute_system_values_options csv_opts = { .has_base_global_invocation_id = false };
      NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_opts);
   }

   NIR_PASS(_, nir, nir_opt_large_constants, NULL, 32);
   nak_preprocess_nir(nir, nak);

   if (stage == MESA_SHADER_COMPUTE) {
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
               nir_address_format_32bit_offset);
   }

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo,
            nir_address_format_32bit_index_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
            nir_address_format_32bit_index_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);
   NIR_PASS(_, nir, nir_shader_tex_pass,
            lower_cranos_tex, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass,
            lower_cranos_descriptors, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_dead_cf);

   if (print_nir)
      nir_print_shader(nir, stderr);

   struct nak_fs_key fs_key;
   memset(&fs_key, 0, sizeof(fs_key));
   struct nak_shader_bin *bin = nak_compile_shader(
      nir, dump_asm, nak, 0,
      stage == MESA_SHADER_FRAGMENT ? &fs_key : NULL);
   if (!bin) {
      fprintf(stderr, "error: nak_compile_shader failed\n");
      ralloc_free(nir);
      nak_compiler_destroy(nak);
      glsl_type_singleton_decref();
      return 1;
   }

   const uint32_t hdr_words = (stage == MESA_SHADER_COMPUTE) ? 0u : 32u;
   const uint32_t hdr_bytes = hdr_words * 4u;

   if (dump_asm && bin->asm_str)
      fprintf(stderr, "%s\n", bin->asm_str);

   if (out_bin) {
      size_t total = hdr_bytes + bin->code_size;
      uint8_t *buf = malloc(total);
      if (!buf) return 1;
      if (hdr_bytes > 0)
         memcpy(buf, bin->info.hdr, hdr_bytes);
      memcpy(buf + hdr_bytes, bin->code, bin->code_size);
      if (!write_all(out_bin, buf, total)) {
         free(buf);
         return 1;
      }
      free(buf);
   }

   if (out_crnv) {
      /* 40-byte CRNV header consumed verbatim by cranos-kernel wgpu::custom passthrough modules. */
      uint32_t meta[10] = {
         0x564E5243u, /* "CRNV" LE */
         1u,          /* format version */
         bin->info.sm,
         (uint32_t)stage,
         bin->info.num_gprs,
         bin->info.slm_size,
         hdr_bytes,
         bin->code_size,
         nir->constant_data_size,
         0u,
      };
      size_t total = sizeof(meta) + hdr_bytes + bin->code_size + nir->constant_data_size;
      uint8_t *buf = malloc(total);
      if (!buf) return 1;
      size_t off = 0;
      memcpy(buf + off, meta, sizeof(meta));
      off += sizeof(meta);
      if (hdr_bytes > 0) {
         memcpy(buf + off, bin->info.hdr, hdr_bytes);
         off += hdr_bytes;
      }
      memcpy(buf + off, bin->code, bin->code_size);
      off += bin->code_size;
      if (nir->constant_data_size > 0)
         memcpy(buf + off, nir->constant_data, nir->constant_data_size);
      bool ok = write_all(out_crnv, buf, total);
      free(buf);
      if (!ok) return 1;
   }

   if (out_rust) {
      if (!write_rust(out_rust, rust_prefix, bin,
                      (const uint8_t *)nir->constant_data,
                      nir->constant_data_size, hdr_words))
         return 1;
   }

   printf("{\"ok\":true,\"sm\":%u,\"cls_eng3d\":\"0x%04x\",\"compiler_id\":\"0x%016llx\",\"stage\":\"%s\",\"entry\":\"%s\","
          "\"hdr_bytes\":%u,\"code_bytes\":%u,\"const_bytes\":%u,"
          "\"num_gprs\":%u,\"slm_size\":%u,\"crs_size\":%u,"
          "\"num_instrs\":%u,\"num_static_cycles\":%llu,"
          "\"spills_mem\":%u,\"fills_mem\":%u}\n",
          bin->info.sm, dev.cls_eng3d, (unsigned long long)compiler_id, stage_name(stage), entry,
          hdr_bytes, bin->code_size, nir->constant_data_size,
          bin->info.num_gprs, bin->info.slm_size, bin->info.crs_size,
          bin->info.num_instrs, (unsigned long long)bin->info.num_static_cycles,
          bin->info.num_spills_to_mem, bin->info.num_fills_from_mem);

   nak_shader_bin_destroy(bin);
   ralloc_free(nir);
   nak_compiler_destroy(nak);
   glsl_type_singleton_decref();
   return 0;
}
