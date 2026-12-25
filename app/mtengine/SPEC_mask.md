# Behaviour specification — text-mask refinement and balloon cleanup

## 1. Inputs and conventions

- Source image: three-channel, unsigned 8-bit image of width \(W\), height \(H\).
- Detection mask: single-channel, unsigned 8-bit image of height \(H_m\), potentially at a different resolution.
- Ordered collection of text regions. Each region supplies:
  - An ordered collection of text-line quadrilaterals, each expressed as four coordinate pairs in source-image coordinates, supporting elementwise scaling and coordinate subtraction.
  - A translated-text string for residue cleanup. This is not consulted during mask refinement.
- Each scaled quadrilateral must expose its vertices, integer axis-aligned bounding rectangle, and estimated font size.

**Reproduction limitation:** The supplied sources omit the quadrilateral constructor, vertex normalization, bounding-box rounding and font-size calculation. Numerically identical reproduction requires matching these external behaviours.

Use OpenCV defaults wherever parameters are unspecified. Rectangle descriptions use origin and dimensions; array crops exclude their upper bounds. Integer conversion truncates toward zero.

## 2. Working resolution

Calculate:

\[
s=\max\left(\min\left(\frac{H_m-H/3}{H_m},1\right),0.5\right)
\]

\[
W'=\operatorname{trunc}(Ws),\qquad H'=\operatorname{trunc}(Hs)
\]

Independently resize both image and detection mask to \(W'\times H'\), using OpenCV ordinary bilinear interpolation, not exact bilinear interpolation.

Replace every strictly positive resized mask value with 255. Leave zero unchanged.

Flatten all lines in region order, preserving within-region order. Multiply every vertex coordinate by \(s\) before constructing its quadrilateral.

**QUIRK:** Scaling uses the unrounded common factor, rather than the actual horizontal and vertical resize ratios. Mask width does not influence the factor.

## 3. Connected-component assignment

For every line bounding rectangle \((x,y,w,h)\), draw a black, one-pixel-thick OpenCV rectangle on the working mask, with inclusive opposite corners \((x,y)\) and \((x+w,y+h)\).

Run OpenCV connected-component labeling with statistics, default eight-connectivity and signed 32-bit labels.

Allocate an independent zero-valued working-resolution mask for every line.

Process foreground labels in ascending numerical order. Ignore components with pixel count \(A\le9\).

For component bounding rectangle \((x,y,w,h)\), construct a continuous Shapely rectangle \(B\) extending from \((x,y)\) to \((x+w,y+h)\).

For every line polygon \(P_i\), calculate:

\[
R_i=\frac{\operatorname{area}(P_i\cap B)}
{\min(A,\operatorname{area}(P_i))}
\]

\[
D_i=\operatorname{distance}(P_i,\operatorname{centroid}(B))
\]

Use Shapely geometry operations. Store both results in single-precision floating-point arrays before selection.

1. Select the first line attaining maximum \(R_i\).
2. Reject the component if \(A\ge\operatorname{area}(P_i)\).
3. If the selected ratio is at most \(0.01\), instead select the first line attaining minimum \(D_i\). Calculate:
   \[
   U=\max(\min(F_i,w,h),10)
   \]
   where \(F_i\) is that line's font size. Reject if \(D_i\ge0.5U\).
4. Otherwise accept the selected assignment.

Set only the component's actual labeled pixels to 255 in its assigned line mask. Accumulate the union bounding rectangle of assigned components using minimum origins and maximum exclusive endpoints.

**QUIRK:** Intersection uses the component bounding rectangle, but the denominator uses actual foreground pixel count. Ratios can exceed one.

**QUIRK:** The area rejection precedes nearest-line fallback and is not repeated after reassignment. Distance uses the bounding rectangle's centroid, not the foreground centroid.

If nothing is assigned, immediately return an all-zero \(H\times W\) unsigned 8-bit mask.

**QUIRK:** With zero lines and any component exceeding nine pixels, maximum selection on an empty array raises an error instead.

## 4. Per-line refinement

Initialize a zero-valued working-resolution output mask. Apply OpenCV bilateral filtering to the entire working image: diameter 17, colour sigma 80, spatial sigma 80, default border handling.

Define rectangle expansion by integer margin \(e\):

\[
X=\max(x-e,0),\qquad Y=\max(y-e,0)
\]

\[
L=\min(w+2e,W'-X-1)
\]

\[
T=\min(h+2e,H'-Y-1)
\]

The resulting rectangle is \((X,Y,L,T)\).

**QUIRK:** Expansion excludes the final image row and column. Clipping the origin does not reduce the requested dimensions correspondingly.

For each line, using its accumulated component rectangle:

\[
t=\min(w,h,F_i)
\]

Expand by \(\operatorname{trunc}(0.1t)\).

Calculate the odd dilation diameter:

\[
d=\max\left(
2\left\lfloor\frac{\operatorname{trunc}(0.3(t+30))}{2}\right\rfloor+1,
3\right)
\]

Construct OpenCV's elliptical \(d\times d\) structuring element.

Extract contiguous mask and filtered-image crops from the expanded rectangle. Skip empty mask crops.

**QUIRK:** Unassigned lines are not explicitly removed. Their rectangle endpoints start at signed 32-bit maximum for minima and minimum for maxima; dimension subtraction wraps, ordinarily producing an empty crop.

### Conditional random field

For each crop of width \(a\), height \(b\):

1. Construct two probability planes, background first: the unsigned-byte bitwise complement of the mask, then the mask itself. Convert to float32 and divide by 255.
2. Arrange as a contiguous \(2\times(ab)\) class-first matrix, flattening pixels in row-major order.
3. Use pydensecrf's softmax-to-unary utility with defaults. Unary energy is negative natural logarithm of probability clipped to \([10^{-5},1]\), without probability rescaling.
4. Instantiate pydensecrf's two-dimensional dense CRF with width \(a\), height \(b\), two classes. Install the contiguous unary energies.
5. Add a Gaussian pairwise potential with spatial standard deviations \((1,1)\), scalar Potts compatibility 3.
6. Add a bilateral pairwise potential using the filtered image crop without channel conversion, spatial standard deviations \((23,23)\), three colour standard deviations \((7,7,7)\), scalar Potts compatibility 20.
7. Both potentials use diagonal kernels and no normalization. Their Gaussian weights follow \(\exp(-\tfrac12\sum_k(\Delta f_k/\sigma_k)^2)\).
8. Run five mean-field inference iterations. Choose the largest marginal per pixel, resolving ties toward background. Reshape row-major to \(b\times a\), multiply class indices by 255 and convert to unsigned 8-bit.

Overwrite the corresponding line-mask crop with this result.

Expand the already expanded rectangle again by \(\lceil d/2\rceil\). Within this second crop, dilate the line mask once using the calculated ellipse, default anchor and border. Bitwise-OR that crop into the working output.

## 5. Final mask

Dilate the complete working output once with OpenCV's \(3\times3\) elliptical element (cross-shaped).

Resize to \(W\times H\) using ordinary OpenCV bilinear interpolation. Replace every strictly positive value with 255.

Return a single-channel unsigned 8-bit mask containing only 0 and 255. No bubble-based suppression occurs.

## 6. Balloon residue cleanup

Modify the supplied image in place, sequentially in region and line order. Skip regions whose translated text is absent, empty or whitespace-only.

For each original-resolution line:

1. Obtain OpenCV's integer bounding rectangle \((x,y,w,h)\). Skip if \(x<3\), \(y<3\), \(x+w+3>W\), or \(y+h+3>H\).
2. Extract an image view and corresponding mask crop extending three pixels beyond all rectangle sides.
3. Rasterize the translated local polygon into a zeroed unsigned-byte plane using OpenCV convex-polygon filling with value 1.
4. Dilate this plane once with a solid \(7\times7\) square. The ring comprises pixels where dilation exceeds the original plane.
5. Calculate the componentwise median image colour \(C\) over ring pixels. Skip if any channel is below 245.
6. Use OpenCV inclusive multichannel range testing with bounds \(C-8\) and \(C+8\). A pixel is uniform only if every channel passes.
7. Require at least 98% uniform ring pixels and 85% uniform interior pixels. Skip if every interior pixel is uniform.
8. Label all nonuniform pixels throughout the crop using OpenCV eight-connected statistics.
9. Retain only foreground components whose bounding width and height are each at most \(\min(w,h)\).
10. Disqualify an entire component if any of its pixels lies outside the polygon or has replacement-mask value below 127.
11. Replace every remaining component pixel with \(C\), using normal NumPy assignment conversion to the image dtype.

**QUIRK:** Overlapping lines observe earlier modifications. The test constrains component dimensions, not pixel count. The routine returns no image.

## 7. Inpainting wrapper and aspect-preserving resize

The visible asynchronous wrapper forwards the image, mask, configuration, requested processing size (default 1024), and verbosity (default false) unchanged to the implementation. The offline implementation delegates unchanged to its inference mechanism. Both return the awaited result directly.

The separate aspect-preserving resize computes \(r=S/\max(H,W)\), rounds \(Wr\) and \(Hr\) independently to nearest integer with ties to even, and uses OpenCV exact bilinear interpolation. Upscaling is permitted.

**Reproduction limitation:** The supplied wrapper excerpt is incomplete. It establishes no additional preprocessing, model-specific resizing, compositing, postprocessing, or invocation order for residue cleanup. These cannot be specified reliably from the supplied material.
