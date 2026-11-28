/*
 * colormaptest.c
 *
 * Copyright (C) 2026, D. R. Commander.
 * For conditions of distribution and use, see the accompanying README.ijg
 * file.
 */

/* This program verifies the per-image isolation of the BMP and Targa (TGA)
   colormap ("palette generation") state when a single JPEG compression
   object services a batch queue of images.  In particular, it verifies that:

   1. A color index that falls outside of an image's own color table causes
      the BMP/TGA reader to throw an error rather than reading out of bounds.

   2. After such an error, the next queued image still uses its own color
      table.  Because every reader's state is allocated from the per-image
      JPEG memory pool and released by jpeg_abort_compress(), no palette
      state (color table, color-table length, row method, or RLE state) can
      leak from one image/tenant to the next, even within a long-lived
      process that reuses its compression object. */

#define JPEG_INTERNALS
#include "cdjpeg.h"
#include <setjmp.h>

#define JMESSAGE(code, string)  string,

static const char * const cdjpeg_message_table[] = {
#include "cderror.h"
  NULL
};

struct my_error_mgr {
  struct jpeg_error_mgr pub;
  jmp_buf setjmp_buffer;
};

static void my_error_exit(j_common_ptr cinfo)
{
  struct my_error_mgr *myerr = (struct my_error_mgr *)cinfo->err;

  /* The out-of-bounds color-index errors are an expected part of this test,
     so suppress the normal error output and rely on the longjmp() below. */
  longjmp(myerr->setjmp_buffer, 1);
}


#define PUT16(array, index, value) { \
  array[index] = (unsigned int)(value) & 0xFF; \
  array[index + 1] = (unsigned int)(value) >> 8; \
}

#define PUT32(array, index, value) { \
  array[index] = (unsigned int)(value) & 0xFF; \
  array[index + 1] = (unsigned int)(value) >> 8; \
  array[index + 2] = (unsigned int)(value) >> 16; \
  array[index + 3] = (unsigned int)(value) >> 24; \
}

#define WIDTH 4
#define HEIGHT 4
#define CMAPLEN 2


/* Build an 8-bit colormapped Windows BMP.  If oob is TRUE, the first pixel
   of every row contains a color index (255) that is outside of the
   two-entry color table.  Every other pixel uses color index 1, so a valid
   image expands entirely to the second color-table entry.  The color table
   is:
     entry 0 = red  (BGR 0, 0, 255)
     entry 1 = green (BGR 0, 255, 0) */
static size_t make_bmp(unsigned char *buf, boolean oob)
{
  unsigned int pitch = WIDTH;             /* 4 pixels == already 4-aligned */
  unsigned int off = 14 + 40 + CMAPLEN * 4;
  unsigned int row, col;

  memset(buf, 0, off + pitch * HEIGHT);

  buf[0] = 'B';
  buf[1] = 'M';
  PUT32(buf, 2, off + pitch * HEIGHT);    /* bfSize */
  PUT32(buf, 10, off);                    /* bfOffBits */
  PUT32(buf, 14, 40);                     /* biSize */
  PUT32(buf, 18, WIDTH);                  /* biWidth */
  PUT32(buf, 22, HEIGHT);                 /* biHeight (bottom-up) */
  PUT16(buf, 26, 1);                      /* biPlanes */
  PUT16(buf, 28, 8);                      /* biBitCount */
  PUT32(buf, 30, 0);                      /* biCompression = BI_RGB */
  PUT32(buf, 46, CMAPLEN);                /* biClrUsed */

  /* RGBQUAD entries are stored as B, G, R, reserved. */
  buf[54 + 0] = 0; buf[54 + 1] = 0; buf[54 + 2] = 255;  /* entry 0 = red */
  buf[54 + 4] = 0; buf[54 + 5] = 255; buf[54 + 6] = 0;  /* entry 1 = green */

  /* Pixel rows are stored bottom-up. */
  for (row = 0; row < HEIGHT; row++) {
    for (col = 0; col < WIDTH; col++) {
      unsigned char index;

      if (oob && col == 0)
        index = 255;                      /* outside of the 2-entry table */
      else
        index = 1;                        /* always color-table entry 1 */
      buf[off + row * pitch + col] = index;
    }
  }

  return off + pitch * HEIGHT;
}


/* Build a top-down, uncompressed, 8-bit colormapped TGA.  If oob is TRUE,
   the first pixel of every row contains a color index (255) that is outside
   of the two-entry color table.  Every other pixel uses color index 1, so a
   valid image expands entirely to the second color-table entry.  The color
   table is:
     entry 0 = blue (BGR 255, 0, 0)
     entry 1 = red  (BGR 0, 0, 255) */
static size_t make_tga(unsigned char *buf, boolean oob)
{
  unsigned int row, col;
  size_t p = 0;

  memset(buf, 0, 18 + CMAPLEN * 3 + WIDTH * HEIGHT);

  buf[0] = 0;                    /* ID length */
  buf[1] = 1;                    /* color map type = present */
  buf[2] = 1;                    /* image type = colormapped, uncompressed */
  PUT16(buf, 3, 0);              /* color map first entry index */
  PUT16(buf, 5, CMAPLEN);        /* color map length */
  buf[7] = 24;                   /* color map entry size (bits) */
  PUT16(buf, 12, WIDTH);         /* image width */
  PUT16(buf, 14, HEIGHT);        /* image height */
  buf[16] = 8;                   /* pixel depth */
  buf[17] = 0x20;                /* image descriptor: top-down */
  p = 18;

  /* Color map entries are stored as B, G, R. */
  buf[p++] = 255; buf[p++] = 0; buf[p++] = 0;    /* entry 0 = blue */
  buf[p++] = 0;   buf[p++] = 0; buf[p++] = 255;  /* entry 1 = red */

  for (row = 0; row < HEIGHT; row++) {
    for (col = 0; col < WIDTH; col++) {
      if (oob && col == 0)
        buf[p++] = 255;                  /* outside of the 2-entry table */
      else
        buf[p++] = 1;                    /* always color-table entry 1 */
    }
  }

  return p;
}


/* Fully read one image through the given source manager and verify every
   expanded pixel against the color table that belongs to the image itself.
   Every valid test image uses color-table entry 1 exclusively, which makes
   the check independent of the BMP/TGA row ordering.
   Returns 0 on success, -1 on failure. */
static int read_and_verify(j_compress_ptr cinfo, cjpeg_source_ptr src,
                           boolean is_tga)
{
  unsigned char expect_rgb[CMAPLEN][3];

  if (is_tga) {
    /* TGA color table: entry 0 = blue, entry 1 = red. */
    expect_rgb[0][0] = 0;   expect_rgb[0][1] = 0; expect_rgb[0][2] = 255;
    expect_rgb[1][0] = 255; expect_rgb[1][1] = 0; expect_rgb[1][2] = 0;
  } else {
    /* BMP color table: entry 0 = red, entry 1 = green. */
    expect_rgb[0][0] = 255; expect_rgb[0][1] = 0;   expect_rgb[0][2] = 0;
    expect_rgb[1][0] = 0;   expect_rgb[1][1] = 255; expect_rgb[1][2] = 0;
  }

  cinfo->next_scanline = 0;
  while (cinfo->next_scanline < cinfo->image_height) {
    JDIMENSION row = cinfo->next_scanline;
    cinfo->next_scanline += (*src->get_pixel_rows)(cinfo, src);

    JSAMPROW pixels = src->buffer[0];
    JDIMENSION col;

    for (col = 0; col < cinfo->image_width; col++) {
      int k;

      for (k = 0; k < 3; k++) {
        if (pixels[col * 3 + k] != expect_rgb[1][k]) {
          fprintf(stderr,
                  "Pixel at (%u, %u) was expanded with the wrong color "
                  "table\n", col, row);
          return -1;
        }
      }
    }
  }

  return 0;
}


/* Run one queue task.  An out-of-bounds (oob) task is expected to fail with
   a libjpeg error; a normal task must succeed and produce pixels matching
   its own color table.  Returns 0 if the observed behavior matches the
   expectation, -1 otherwise. */
static int run_task(j_compress_ptr cinfo, boolean is_tga, boolean oob,
                    const char *task_name)
{
  struct my_error_mgr *myerr = (struct my_error_mgr *)cinfo->err;
  unsigned char buf[512];
  size_t len;
  FILE *file;
  cjpeg_source_ptr src;
  int expected_error;
  int observed_error = 0;

  len = is_tga ? make_tga(buf, oob) : make_bmp(buf, oob);

  file = fmemopen(buf, len, "rb");
  if (!file) {
    fprintf(stderr, "%s: could not open memory file\n", task_name);
    return -1;
  }

  if (setjmp(myerr->setjmp_buffer)) {
    /* A libjpeg error was thrown. */
    observed_error = 1;
    jpeg_abort_compress(cinfo);
    fclose(file);
    if (!oob) {
      fprintf(stderr, "%s: valid image rejected unexpectedly\n", task_name);
      return -1;
    }
    return 0;
  }

  src = is_tga ? jinit_read_targa(cinfo) :
                 jinit_read_bmp(cinfo, FALSE);
  src->input_file = file;
  (*src->start_input)(cinfo, src);
  (*cinfo->mem->realize_virt_arrays)((j_common_ptr)cinfo);

  expected_error = oob;
  if (read_and_verify(cinfo, src, is_tga) == -1) {
    fclose(file);
    jpeg_abort_compress(cinfo);
    return -1;
  }

  fclose(file);
  jpeg_abort_compress(cinfo);

  if (expected_error && !observed_error) {
    fprintf(stderr,
            "%s: out-of-bounds color index was not rejected\n", task_name);
    return -1;
  }

  return 0;
}


int main(void)
{
  struct jpeg_compress_struct cinfo;
  struct my_error_mgr myerr;
  struct jpeg_error_mgr *jerr = &myerr.pub;

  cinfo.err = jpeg_std_error(jerr);
  jerr->error_exit = my_error_exit;
  jerr->addon_message_table = cdjpeg_message_table;
  jerr->first_addon_message = JMSG_FIRSTADDONCODE;
  jerr->last_addon_message = JMSG_LASTADDONCODE;

  jpeg_create_compress(&cinfo);
  cinfo.in_color_space = JCS_RGB;
  jpeg_set_defaults(&cinfo);

  fprintf(stderr, "Testing BMP/TGA color-table isolation in a batch queue "
          "...\n");

  /* Repeat the four-task sequence several times so that a reused memory pool
     cannot hide a one-off initialization problem. */
  int iteration;
  for (iteration = 0; iteration < 10; iteration++) {
    /* Tenant A: malformed BMP with an out-of-bounds color index. */
    if (run_task(&cinfo, FALSE, TRUE, "malformed BMP task") == -1)
      goto bailout;
    /* Tenant B: valid TGA that must keep using its own color table. */
    if (run_task(&cinfo, TRUE, FALSE, "valid TGA task after BMP error") == -1)
      goto bailout;
    /* Tenant C: malformed TGA with an out-of-bounds color index. */
    if (run_task(&cinfo, TRUE, TRUE, "malformed TGA task") == -1)
      goto bailout;
    /* Tenant D: valid BMP that must keep using its own color table. */
    if (run_task(&cinfo, FALSE, FALSE, "valid BMP task after TGA error") == -1)
      goto bailout;
  }

  jpeg_destroy_compress(&cinfo);
  fprintf(stderr, "GREAT SUCCESS!\n");
  return 0;

bailout:
  jpeg_destroy_compress(&cinfo);
  return -1;
}
