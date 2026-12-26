#include "graphics/host_gpu/renderer/pipeline/descriptors.h"

#include "common/hostProfile.h"
#include "common/alignment.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/freezeTrace.h"
#include "common/flightRecorder.h"
#include "common/liveSwitches.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/bindingMemo.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/drawFeatures.h"
#include "graphics/host_gpu/renderer/drawReuse.h"
#include "graphics/host_gpu/renderer/helperPass.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/pipelineParts.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/resolveCache.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"

#include <atomic>
#include "kernel/memory.h"

#include <chrono>
#include <cinttypes>
#include <mutex>
#include <unordered_set>
#include <algorithm>
#include <xxhash.h>
#include <array>
#include <atomic>
#include <cstdlib>
#include <bit>
#include <fmt/format.h>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics {

namespace {

using BindingKind = ShaderRecompiler::IR::DescriptorBindingKind;

} // namespace

vk::DescriptorType NativeDescriptorType(BindingKind kind) {
	const auto image_class = ShaderRecompiler::IR::ImageBindingResourceClass(kind);
	if (image_class == ShaderRecompiler::IR::ImageResourceClass::Sampled) {
		return vk::DescriptorType::eSampledImage;
	}
	if (image_class == ShaderRecompiler::IR::ImageResourceClass::Storage) {
		return vk::DescriptorType::eStorageImage;
	}
	switch (kind) {
		case BindingKind::Samplers: return vk::DescriptorType::eSampler;
		case BindingKind::Buffers:
		case BindingKind::Gds:
		case BindingKind::BdaPagetable:
		case BindingKind::FaultBuffer:
		case BindingKind::FlattenedSrt:
		case BindingKind::ShaderData:
		case BindingKind::SharedMemory: return vk::DescriptorType::eStorageBuffer;
		case BindingKind::Count: EXIT("invalid native descriptor binding kind");
	}
	EXIT("invalid native descriptor binding kind");
}

vk::DescriptorImageInfo MakeImageInfo(const TextureBinding& texture, uint32_t element) {
	if (!texture.image_id) {
		EXIT_IF(texture.image_view != nullptr || !texture.mip_views.empty());
		return {nullptr, nullptr, vk::ImageLayout::eGeneral};
	}
	vk::ImageView view = nullptr;
	if (texture.mip_views.empty()) {
		if (element == 0u) {
			view = texture.image_view;
		}
	} else if (element < texture.mip_views.size()) {
		view = texture.mip_views[element];
	}
	EXIT_IF(view == nullptr || texture.layout == vk::ImageLayout::eUndefined);
	return {nullptr, view, texture.layout};
}

static Prospero::ImageType TextureType(const ShaderTextureResource& descriptor) {
	const auto type = descriptor.Type();
	return type == Prospero::ImageType::kCube ? Prospero::ImageType::kColor2DArray : type;
}

// 1D textures are 2D images one texel high, so they share 2D surfaces at their address.
static Prospero::ImageType TextureBaseType(Prospero::ImageType type) {
	switch (type) {
		case Prospero::ImageType::kColor1D:
		case Prospero::ImageType::kColor1DArray:
		case Prospero::ImageType::kColor2DArray:
		case Prospero::ImageType::kColor2DMsaa:
		case Prospero::ImageType::kColor2DMsaaArray: return Prospero::ImageType::kColor2D;
		default: return type;
	}
}

static bool IsMultisampledTexture(Prospero::ImageType type) {
	return type == Prospero::ImageType::kColor2DMsaa ||
	       type == Prospero::ImageType::kColor2DMsaaArray;
}

static bool ReadsTexels(const ShaderRecompiler::IR::BufferResource& resource) {
	return resource.formatted || (resource.read && Config::SyncRawImageBuffersEnabled());
}

static vk::DescriptorBufferInfo
NativeStorageBuffer(RenderContext& context, const PreparedBindings::BufferSource& source,
                    const ShaderRecompiler::IR::BufferResource& resource, uint32_t& buffer_offset) {
	buffer_offset = 0;

	const auto& [address, size, id] = source;
	if (address == 0 || size == 0) {
		// Null descriptors read zero and drop writes, with or without shader bounds checks.
		return {nullptr, 0, vk::WholeSize};
	}
	if (::Common::FlightRecorder::Enabled()) {
		// Draws read far more buffers than anybody needs recorded.
		if (resource.written) {
			::Common::FlightRecorder::Note(resource.read ? "shader-read-write" : "shader-write",
			                               address, size);
		} else if (size >= 0x4000 && ::Common::FlightRecorder::InDispatch()) {
			::Common::FlightRecorder::Note("shader-read", address, size);
		}
		if (::Common::FlightRecorder::InDispatch()) {
			context.GetBufferCache().FlightBind(address, size, resource.written);
		}
	}
	const auto& graphics  = context.GetGraphics();
	const auto  alignment = graphics.StorageMinAlignment();
	if (size > graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange) {
		EXIT("storage buffer range is unsupported\n");
	}
	auto [buffer, offset] = context.GetBufferCache().ObtainBuffer(
	    address, size, resource.written, ReadsTexels(resource), id);
	const auto aligned_offset = Common::AlignDown(offset, alignment);
	const auto adjustment     = offset - aligned_offset;
	const auto max_range      = graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange;
	if (adjustment >= 256 || size > max_range - adjustment) {
		EXIT("storage buffer offset adjustment is unsupported\n");
	}
	buffer_offset = static_cast<uint32_t>(adjustment);
	const vk::DescriptorBufferInfo result {buffer->Handle(), aligned_offset, size + adjustment};
	if (resource.written) {
		context.GetTextureCache().InvalidateMemoryFromGPU(address, size);
	}
	return result;
}

// Reserved and unsupported T# fields must be zero; perf_mod only scales sampler state and the
// mip-stats counter only counts sampling.
static bool IsCanonicalTextureEncoding(const ShaderTextureResource& descriptor, bool r128) {
	constexpr uint32_t field1_reserved_mask = 1u << 29u;
	constexpr uint32_t field2_reserved_mask = 0xf0003000u;
	const uint32_t     field3_expected = descriptor.DstSelXYZW() |
	                                     (static_cast<uint32_t>(descriptor.BaseLevel()) << 12u) |
	                                     (static_cast<uint32_t>(descriptor.LastLevel()) << 16u) |
	                                     (static_cast<uint32_t>(descriptor.TileMode()) << 20u) |
	                                     (static_cast<uint32_t>(descriptor.Type()) << 28u);
	const uint32_t     field4_expected = descriptor.Depth() | (descriptor.BaseArray5() << 16u);
	const uint32_t     field5_expected = (static_cast<uint32_t>(descriptor.PerfMod5()) << 20u) |
	                                     (uint32_t {descriptor.MipStatsCntEn()} << 25u) |
	                                     (static_cast<uint32_t>(descriptor.MaxMip()) << 4u);
	if ((descriptor.fields[1] & field1_reserved_mask) != 0 ||
	    (descriptor.fields[2] & field2_reserved_mask) != 0 || descriptor.fields[3] != field3_expected) {
		return false;
	}
	if (r128) {
		return descriptor.fields[4] == 0 && descriptor.fields[5] == 0 && descriptor.fields[6] == 0 &&
		       descriptor.fields[7] == 0;
	}
	// Word 5 fields that do not change how texels are read: ARRAY_PITCH (bits 0-3) outside 3D
	// textures, MIN_LOD_WARN (bits 8-19, a streaming-feedback threshold), LINKED_RESOURCE (bit
	// 24) and PRT_DEFAULT (bit 26). The Last of Us Part I sets ARRAY_PITCH and MIN_LOD_WARN on
	// 2D-array depth T#s.
	const uint32_t field5_ignored =
	    0x000fff00u | (1u << 24u) | (1u << 26u) |
	    (descriptor.Type() != Prospero::ImageType::kColor3D ? 0xfu : 0u);
	return descriptor.fields[4] == field4_expected &&
	       (descriptor.fields[5] & ~field5_ignored) == field5_expected;
}

bool IsSupportedDepthTextureEncoding(const ShaderTextureResource& descriptor, bool r128) {
	if (!IsCanonicalTextureEncoding(descriptor, r128)) {
		return false;
	}
	if (r128) {
		return true;
	}
	// Bits 0-7 name the mip-stats counter. A clear COMPRESSION_EN disables the metadata and its
	// settings, MSAA_DEPTH included (The Last of Us Part I sets it on a 2D-array depth T#).
	const auto         metadata_control = descriptor.fields[6] & 0x00ffff00u;
	constexpr uint32_t pipe_aligned     = 1u << 19u;
	if (!descriptor.MetaCompress()) {
		return true;
	}
	if (descriptor.MsaaDepth() && !IsMultisampledTexture(descriptor.Type())) {
		return false;
	}
	constexpr uint32_t htile_control = pipe_aligned | 1u << 21u;
	const uint32_t expected_control  = htile_control | (descriptor.MsaaDepth() ? (1u << 10u) : 0u);
	const auto     metadata_addr     = descriptor.MetaAddr() << 8u;
	return metadata_control == expected_control && GuestRange {metadata_addr, 1}.Valid() &&
	       (metadata_addr & 0x7fffu) == 0 &&
	       descriptor.TileMode() == Prospero::TileMode::kDepth;
}

static void ValidateSampledDepthBinding(const ShaderRecompiler::IR::ImageResource& resource,
                                        const ShaderTextureResource& descriptor, const Image& image,
                                        vk::Format view_format, uint64_t size) {
	const bool resource_ok = IsSupportedSampledDepthResource(resource);
	// Comparison sampling changes the host format, not the guest metadata encoding.
	const bool encoding_ok = descriptor.TileMode() != Prospero::TileMode::kDepth ||
	                         IsSupportedDepthTextureEncoding(descriptor, resource.r128);
	const bool view_ok =
	    IsSupportedSampledDepthView(image.info.pixel_format, view_format, descriptor.DstSelXYZW());
	if (resource_ok && encoding_ok && view_ok) {
		return;
	}
	const auto descriptor_pitch =
	    TileGetTexturePitch(descriptor.Format(), static_cast<uint32_t>(descriptor.Width5()) + 1u,
	                        descriptor.TileMode());
	EXIT("unsupported sampled depth image: resource=%d encoding=%d view=%d "
	     "class=%u numeric=%u dimension=%u mip_mode=%u read=%d written=%d atomic=%d compare=%d "
	     "guest_format=%u swizzle=0x%03x image_format=%d view_format=%d image_layers=%u "
	     "descriptor_type=%u base_array=%u depth=%u descriptor_pitch=%u target_pitch=%u "
	     "addr=0x%016" PRIx64 " size=0x%016" PRIx64
	     " dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
	     resource_ok, encoding_ok, view_ok,
	     static_cast<uint32_t>(resource.resource_class),
	     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(resource.dimension),
	     static_cast<uint32_t>(resource.mip_mode), resource.read, resource.written, resource.atomic,
	     resource.depth_compare, static_cast<uint32_t>(descriptor.Format()),
	     descriptor.DstSelXYZW(), static_cast<int>(image.info.pixel_format),
	     static_cast<int>(view_format), image.info.resources.layers,
	     static_cast<uint32_t>(descriptor.Type()), descriptor.BaseArray5(), descriptor.Depth(),
	     descriptor_pitch, image.info.pitch, descriptor.Base40(), size, descriptor.fields[0],
	     descriptor.fields[1], descriptor.fields[2], descriptor.fields[3], descriptor.fields[4],
	     descriptor.fields[5], descriptor.fields[6], descriptor.fields[7]);
}

static bool IsSupportedStorageTextureDescriptor(const ShaderRecompiler::IR::ImageResource& resource,
                                                const ShaderTextureResource& descriptor) {
	const auto tile              = descriptor.TileMode();
	const bool is_color_1d       = descriptor.Type() == Prospero::ImageType::kColor1D;
	const bool is_color_1d_array = descriptor.Type() == Prospero::ImageType::kColor1DArray;
	const bool valid_1d_slice =
	    (is_color_1d && descriptor.Depth() == 0 && descriptor.BaseArray5() == 0) ||
	    (is_color_1d_array && descriptor.BaseArray5() <= descriptor.Depth());
	const bool is_1d = resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim1D &&
	                   descriptor.Height5() == 0 && valid_1d_slice;
	const bool is_1d_array =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim1DArray &&
	    is_color_1d_array && descriptor.Height5() == 0 &&
	    descriptor.BaseArray5() <= descriptor.Depth();
	const bool is_color_2d       = descriptor.Type() == Prospero::ImageType::kColor2D;
	const bool is_color_2d_array = descriptor.Type() == Prospero::ImageType::kColor2DArray;
	const bool valid_2d_slice =
	    (is_color_2d && descriptor.Depth() == 0 && descriptor.BaseArray5() == 0) ||
	    (is_color_2d_array && descriptor.BaseArray5() <= descriptor.Depth());
	const bool is_2d =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2D && valid_2d_slice;
	// Storage cube coordinates address individual faces, including partial cube views.
	const bool is_cube = resource.cube && descriptor.Type() == Prospero::ImageType::kCube &&
	                     descriptor.Width5() == descriptor.Height5() &&
	                     descriptor.BaseArray5() <= descriptor.Depth();
	const bool is_2d_array =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DArray &&
	    ((!resource.cube && is_color_2d_array && descriptor.BaseArray5() <= descriptor.Depth()) ||
	     is_cube);
	const bool is_3d = resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim3D &&
	                   descriptor.Type() == Prospero::ImageType::kColor3D &&
	                   descriptor.BaseArray5() == 0;
	const bool is_2d_msaa =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaa &&
	    descriptor.Type() == Prospero::ImageType::kColor2DMsaa && descriptor.Depth() == 0 &&
	    descriptor.BaseArray5() == 0;
	TileTextureBlockLayout tile_layout {};
	bool                   supported_tile = false;
	switch (tile) {
		case Prospero::TileMode::kLinear: supported_tile = true; break;
		case Prospero::TileMode::kDepth:
			supported_tile =
			    !resource.read && !Prospero::IsFmaskTextureFormat(descriptor.Format()) &&
			    (is_2d || is_2d_array) &&
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		case Prospero::TileMode::kStandard256B:
			supported_tile =
			    (is_2d || is_2d_array) &&
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		case Prospero::TileMode::kStandard4KB:
		case Prospero::TileMode::kStandard64KB:
			supported_tile =
			    TileGetTextureBlockLayout(descriptor.Format(), tile, is_3d, tile_layout);
			break;
		case Prospero::TileMode::kRenderTarget:
			supported_tile =
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		default: break;
	}
	const auto swizzle = descriptor.DstSelXYZW();
	const bool supported_swizzle =
	    IsValidImageSwizzle(swizzle) &&
	    (swizzle == DstSel(4, 5, 6, 7) || !resource.read || resource.atomic);
	// A 4.8 fixed-point MIN_LOD at or below BASE_LEVEL clamps no level of the view.
	return (is_1d || is_1d_array || is_2d || is_2d_array || is_3d || is_2d_msaa) &&
	       supported_tile && descriptor.BaseLevel() <= descriptor.LastLevel() &&
	       descriptor.MinLod() <= descriptor.BaseLevel() * 256u && supported_swizzle &&
	       descriptor.BCSwizzle() == 0 && !descriptor.MsaaDepth();
}

void ValidateStorageTexture(const ShaderRecompiler::IR::ImageResource& resource,
                            const ShaderTextureResource& descriptor, uint64_t size) {
	const auto format        = descriptor.Format();
	const bool resource_ok   = IsSupportedStorageImageResource(resource);
	const bool descriptor_ok = IsSupportedStorageTextureDescriptor(resource, descriptor);
	const bool encoding_ok   = IsCanonicalTextureEncoding(descriptor, resource.r128);
	const bool uint_resource    = resource.numeric_class == Prospero::TextureNumericClass::Uint;
	const bool raw_sint_storage = uint_resource &&
	    ShaderRecompiler::IR::RawSignedStorageFormat(resource, format) != Prospero::BufferFormat::kInvalid;
	const auto numeric_class =
	    Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	const bool format_ok = resource.atomic
	    ? ShaderRecompiler::IR::IsSupportedAtomicImageFormat(format, resource.atomic64)
	    : raw_sint_storage || (numeric_class != Prospero::TextureNumericClass::Unsupported &&
	                           numeric_class != Prospero::TextureNumericClass::Sint &&
	                           uint_resource == (numeric_class == Prospero::TextureNumericClass::Uint));
	if (resource_ok && descriptor_ok && encoding_ok && format_ok && size != 0) {
		return;
	}
	EXIT("unsupported storage texture: resource=%d descriptor=%d encoding=%d format=%d "
	     "class=%u numeric=%u dimension=%u mip_mode=%u atomic=%d compare=%d "
	     "base_level=%u last_level=%u max_mip=%u min_lod=%u base_array=%u bc=%u msaa=%d "
	     "depth_tile_bpe=%u swizzle_ok=%d "
	     "addr=0x%016" PRIx64 " size=0x%016" PRIx64
	     " extent=%ux%ux%u type=%u format=%u tile=%u swizzle=0x%03x read=%d written=%d "
	     "dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
	     resource_ok, descriptor_ok, encoding_ok, format_ok,
	     static_cast<uint32_t>(resource.resource_class),
	     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(resource.dimension),
	     static_cast<uint32_t>(resource.mip_mode), resource.atomic, resource.depth_compare,
	     descriptor.BaseLevel(), descriptor.LastLevel(), descriptor.MaxMip(), descriptor.MinLod(),
	     descriptor.BaseArray5(), descriptor.BCSwizzle(), descriptor.MsaaDepth(),
	     Prospero::RenderTargetBytesPerElement(format),
	     IsValidImageSwizzle(descriptor.DstSelXYZW()), descriptor.Base40(), size,
	     static_cast<uint32_t>(descriptor.Width5()) + 1u,
	     static_cast<uint32_t>(descriptor.Height5()) + 1u,
	     static_cast<uint32_t>(descriptor.Depth()) + 1u, static_cast<uint32_t>(descriptor.Type()),
	     static_cast<uint32_t>(format), static_cast<uint32_t>(descriptor.TileMode()),
	     descriptor.DstSelXYZW(), resource.read, resource.written, descriptor.fields[0],
	     descriptor.fields[1], descriptor.fields[2], descriptor.fields[3], descriptor.fields[4],
	     descriptor.fields[5], descriptor.fields[6], descriptor.fields[7]);
}

// sRGB views decode before filtering; a sampler that skips degamma reads through a UNorm view.
static vk::Format SampledViewFormat(const GraphicContext& graphics, Prospero::BufferFormat format,
                                    vk::Format pixel_format, bool skip_degamma) {
	if (skip_degamma) return SrgbUnormViewFormat(pixel_format);
	switch (format) {
		case Prospero::BufferFormat::k8Srgb:
			return graphics.r8_srgb_views ? vk::Format::eR8Srgb : pixel_format;
		case Prospero::BufferFormat::k8_8Srgb:
			return graphics.r8g8_srgb_views ? vk::Format::eR8G8Srgb : pixel_format;
		default: return pixel_format;
	}
}

// Atomics and raw signed stores use unsigned integer views; sRGB images store through UNorm.
static vk::Format StorageViewFormat(const ShaderRecompiler::IR::ImageResource& resource,
                                    Prospero::BufferFormat format, vk::Format pixel_format) {
	if (resource.atomic64) return vk::Format::eR64Uint;
	if (resource.atomic) return vk::Format::eR32Uint;
	const auto raw_sint_format = ShaderRecompiler::IR::RawSignedStorageFormat(resource, format);
	if (raw_sint_format != Prospero::BufferFormat::kInvalid) return VulkanFormat(raw_sint_format);
	return SrgbUnormViewFormat(pixel_format);
}

static ImageViewInfo TextureViewInfo(const ShaderRecompiler::IR::ImageResource& resource,
                                     const ShaderTextureResource& descriptor, vk::Format format,
                                     const SurfaceFormatInfo& surface_format, bool storage,
                                     uint32_t view_levels, uint32_t image_layers) {
	ImageViewInfo view {};
	view.format      = format;
	view.aspect      = vk::ImageAspectFlagBits::eColor;
	view.base_level  = descriptor.BaseLevel();
	view.level_count = view_levels;
	// A minimum LOD past the last level (Uncharted PPSA05389 binds such descriptors) is clamped
	// to the last level instead of stopping the emulator.
	auto min_lod = descriptor.MinLod();
	if (min_lod > descriptor.LastLevel() * 256u) {
		static std::atomic<uint32_t> warned {0};
		if (warned.fetch_add(1, std::memory_order_relaxed) < 32u) {
			LOGF("Warning: texture minimum LOD exceeds last mip level, clamped: min_lod=%u "
			     "last_level=%u addr=0x%010" PRIx64 "\n",
			     min_lod, descriptor.LastLevel(), descriptor.Base40());
		}
		min_lod = descriptor.LastLevel() * 256u;
	}
	const auto base_lod = view.base_level * 256u;
	if (min_lod > base_lod) {
		view.min_lod = min_lod - base_lod;
	}
	view.usage = storage ? vk::ImageUsageFlagBits::eStorage : vk::ImageUsageFlagBits::eSampled;
	auto swizzle = descriptor.DstSelXYZW();
	if (!storage && swizzle == DstSel(7, 7, 7, 7) &&
	    surface_format.vk_format == vk::Format::eR8Unorm && Config::AlphaViewReadsRedEnabled()) {
		static std::atomic<uint32_t> logged {0};
		if (logged.fetch_add(1, std::memory_order_relaxed) < 8u) {
			LOGF("Alpha-only view of a one-channel texture reads its channel: addr=0x%010" PRIx64
			     "\n",
			     descriptor.Base40());
		}
		swizzle = DstSel(4, 4, 4, 4);
	}
	view.mapping =
	    storage || resource.conversion_format != Prospero::BufferFormat::kInvalid
	        ? vk::ComponentMapping {}
	        : TextureGetComponentMapping(swizzle, surface_format.host_to_storage);
	switch (resource.dimension) {
		case ShaderRecompiler::Decoder::ImageDimension::Dim3D:
			view.type        = vk::ImageViewType::e3D;
			view.base_layer  = 0;
			view.layer_count = 1;
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim1DArray:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DArray:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaaArray:
			view.type       = vk::ImageViewType::e2DArray;
			view.base_layer = descriptor.BaseArray5();
			if (view.base_layer >= image_layers) {
				EXIT("texture array base layer is out of bounds\n");
			}
			view.layer_count = image_layers - view.base_layer;
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim1D:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2D:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaa:
			view.type       = vk::ImageViewType::e2D;
			view.base_layer = descriptor.BaseArray5();
			if (view.base_layer >= image_layers) {
				EXIT("texture base layer is out of bounds\n");
			}
			view.layer_count = 1;
			break;
		default: EXIT("unsupported texture view dimension\n");
	}
	return view;
}

static bool ResolveTextureMipView(ImageInfo& info, uint32_t physical_levels, bool metadata,
                                  uint32_t view_levels, uint32_t& base_level) {
	if (!info.IsTiled()) {
		return false;
	}
	ImageInfo physical = info;
	// A view entirely past MAX_MIP addresses its own chain starting at its base mip (PPSA02110
	// compresses mip 1 through a T# that declares one level).
	if (base_level >= physical_levels) {
		const auto mip  = info.MipExtent(base_level);
		physical.extent = {mip.width, mip.height, info.IsVolume() ? mip.depth : 1u};
		physical_levels = view_levels;
	}
	physical.resources.levels = physical_levels;
	physical.UpdateSize();
	info.UpdateSize();
	const auto same_mip = [&](uint32_t target, uint32_t source) {
		return physical.mip_layout[target] == info.mip_layout[source] &&
		       physical.MipExtent(target) == info.MipExtent(source);
	};
	if (physical.first_tail_level == info.first_tail_level &&
	    physical.tiled_slice_stride == info.tiled_slice_stride &&
	    physical.data.size == info.data.size) {
		bool matches = true;
		for (uint32_t level = 0; level < physical_levels; ++level) {
			matches &= same_mip(level, level);
		}
		if (matches) {
			return true;
		}
	}
	if (metadata ||
	    (info.TransferLayers() > 1 && physical.tiled_slice_stride != info.tiled_slice_stride)) {
		return false;
	}
	// T# addresses the last mip. A view can select the same stored subresources
	// with different mip indices; inaccessible mips need no host representation.
	for (uint32_t base = 0; base + view_levels <= physical_levels; ++base) {
		bool matches = true;
		for (uint32_t i = 0; i < view_levels; ++i) {
			const auto source = base_level + i;
			const auto target = base + i;
			if (!same_mip(target, source) ||
			    (target >= physical.first_tail_level) != (source >= info.first_tail_level)) {
				matches = false;
				break;
			}
		}
		if (matches) {
			info       = std::move(physical);
			base_level = base;
			return true;
		}
	}
	return false;
}

// KYTY_RESIDENT_MIPS: leaves the levels before the view out of the image. What the view shows, its
// size and its level count stay the same.
static void DropUnusedLevels(TextureCache& cache, TextureCache::ImageDesc& desc, bool storage,
                             uint32_t& view_base) {
	using Levels       = Common::TextureLoads::Levels;
	const bool enabled = TextureCache::ResidentMipsEnabled();
	if (!enabled && !Common::TextureLoads::Enabled()) {
		return;
	}
	auto& info      = desc.info;
	desc.full_size  = info.data.size;
	desc.used_size  = info.data.size;
	desc.guest_base = view_base;
	if (view_base == 0) {
		return;
	}
	if (storage || !info.IsTiled() || info.IsVolume() || info.IsDepth() || info.samples != 1 ||
	    info.resources.layers != 1 || info.resources.levels < 2) {
		desc.levels = Levels::Shape;
		return;
	}
	const auto skip = std::min({view_base, info.first_tail_level, info.resources.levels - 2u});
	if (skip == 0) {
		desc.levels = Levels::SmallTail;
		return;
	}
	ImageInfo used;
	if (!info.WithoutLevels(skip, used)) {
		desc.levels = Levels::Layout;
		return;
	}
	desc.used_size = used.data.size;
	if (info.HasMetadata()) {
		desc.levels = Levels::Compressed;
		return;
	}
	// The mips of other formats are often drawn one by one, each through a view of its own.
	if (!info.IsBlock()) {
		desc.levels = Levels::NotBlock;
		return;
	}
	if (!enabled) {
		desc.levels = Levels::Off;
		return;
	}
	bool       gpu_written = false;
	const auto left_out    = cache.FindLargerLevels(info, skip, gpu_written);
	if (left_out == skip && gpu_written) {
		desc.levels = Levels::GpuWritten;
		return;
	}
	if (left_out != skip) {
		desc.levels = Levels::LargerKept;
		if (left_out == 0 || !info.WithoutLevels(left_out, used)) {
			return;
		}
	} else {
		desc.levels = Levels::Dropped;
	}
	info = used;
	view_base -= left_out;
}

// The resource fields a resolve reads; where in the shader it is used does not matter.
static uint64_t TextureMemoKey(const ShaderRecompiler::IR::ImageResource&   resource,
                               const ShaderRecompiler::IR::DescriptorValue& value) {
	const uint32_t fields[] = {
	    static_cast<uint32_t>(resource.resource_class), static_cast<uint32_t>(resource.numeric_class),
	    static_cast<uint32_t>(resource.dimension),      static_cast<uint32_t>(resource.mip_mode),
	    resource.mip_count,                             static_cast<uint32_t>(resource.conversion_format),
	    resource.shader_swizzle,                        static_cast<uint32_t>(resource.srgb_decode),
	    static_cast<uint32_t>(resource.read) | static_cast<uint32_t>(resource.written) << 1u |
	        static_cast<uint32_t>(resource.atomic) << 2u | static_cast<uint32_t>(resource.atomic64) << 3u |
	        static_cast<uint32_t>(resource.unfiltered_access_only) << 4u |
	        static_cast<uint32_t>(resource.sample_access_only) << 5u |
	        static_cast<uint32_t>(resource.depth_compare) << 6u |
	        static_cast<uint32_t>(resource.skip_degamma) << 7u | static_cast<uint32_t>(resource.cube) << 8u |
	        static_cast<uint32_t>(resource.r128) << 9u,
	    value.dword_count};
	return XXH3_64bits_withSeed(value.dwords.data(), sizeof(value.dwords),
	                            XXH3_64bits(fields, sizeof(fields)));
}

TextureBinding RenderExecutor::ResolveTexture(const ShaderRecompiler::IR::ImageResource&   resource,
                                              const ShaderRecompiler::IR::DescriptorValue& value) {
	const bool memo = ResolveMemoEnabled() && !m_lod_stats && !resource.heap &&
	                  resource.indirect_root == ShaderRecompiler::IR::ImageResource::NoIndirectImage;
	if (!memo) {
		return ResolveTextureUncached(resource, value);
	}
	const auto key = TextureMemoKey(resource, value);
	if (const auto it = m_texture_memo.find(key); it != m_texture_memo.end()) {
		const auto& entry = it->second;
		if (entry.value == value && entry.binding.image_id &&
		    m_context.GetResolveCache().Reuse(entry.binding.image_id, entry.binding.desc.stamp)) {
			KYTY_HOST_SCOPE("desc.resolve-texture-hit");
			return {entry.binding.image_id, nullptr, entry.binding.desc, entry.binding.layout, {}};
		}
	}
	auto binding = ResolveTextureUncached(resource, value);
	if (binding.image_id && binding.desc.stamp.epoch != 0) {
		if (m_texture_memo.size() >= 16384) {
			m_texture_memo.clear();
		}
		m_texture_memo[key] = {value, {binding.image_id, nullptr, binding.desc, binding.layout, {}}};
	}
	return binding;
}

TextureBinding RenderExecutor::ResolveTextureUncached(
    const ShaderRecompiler::IR::ImageResource& resource,
    const ShaderRecompiler::IR::DescriptorValue& value) {
	KYTY_HOST_SCOPE("desc.resolve-texture");
	if (resource.atomic64 && !m_context.GetGraphics().shader_image_int64_atomics_enabled) {
		EXIT("64-bit image atomics require shaderImageInt64Atomics\n");
	}
	auto descriptor = DecodeNativeDescriptor<ShaderTextureResource>(value);
	const bool storage = resource.written;
	if (storage) {
		ValidateStorageImageResource(resource);
	}

	auto& texture_cache = m_context.GetTextureCache();
	if (descriptor.IsNull()) {
		return {.layout = vk::ImageLayout::eGeneral};
	}
	// Image heap resolves do not follow the draws that sample them and storage access is not
	// sampling: neither reports samples.
	if (m_lod_stats && descriptor.MipStatsCntEn() && !resource.heap && !storage) {
		auto&         counter = m_mip_stats[descriptor.MipStatsCntId()];
		const uint8_t base    = descriptor.BaseLevel();
		counter.finest_level  = std::min(counter.finest_level, base);
		if (descriptor.MinLod() > base << 8u) {
			counter.clamped = true;
		} else {
			counter.unclamped = true;
		}
	}

	const auto address         = descriptor.Base40();
	const auto width           = static_cast<uint32_t>(descriptor.Width5()) + 1u;
	const auto height          = static_cast<uint32_t>(descriptor.Height5()) + 1u;
	const auto base_level      = descriptor.BaseLevel();
	const auto last_level      = descriptor.LastLevel();
	const auto type            = TextureType(descriptor);
	const bool multisampled    = IsMultisampledTexture(type);
	const auto max_mip         = resource.r128 ? last_level : descriptor.MaxMip();
	const auto physical_levels = multisampled ? 1u : static_cast<uint32_t>(max_mip) + 1u;
	// IMAGE_STORE addresses BASE_LEVEL; only IMAGE_STORE_MIP selects other view mips.
	const bool single_storage_mip =
	    storage && resource.mip_mode != ShaderRecompiler::IR::ImageMipMode::Dynamic;
	auto view_levels = multisampled || single_storage_mip
	                       ? 1u
	                       : static_cast<uint32_t>(last_level - base_level) + 1u;
	auto levels =
	    multisampled ? 1u : std::max(physical_levels, base_level + view_levels);
	const auto tile       = descriptor.TileMode();
	const bool depth_tile = tile == Prospero::TileMode::kDepth;
	const bool msaa_tile  = depth_tile || tile == Prospero::TileMode::kRenderTarget;
	const bool msaa_array = type == Prospero::ImageType::kColor2DMsaaArray;
	// A T# the texture cache cannot hold stops the emulator further down. Uncharted: Legacy of
	// Thieves binds stray words as textures now and then (ull_18), so bind nothing instead, as for
	// a null descriptor, and report each one once so a real layout can still be supported.
	const auto unsupported = [&](const char* reason) -> TextureBinding {
		static std::mutex                   logged_mutex;
		static std::unordered_set<uint64_t> logged;
		const auto key = XXH3_64bits(descriptor.fields, sizeof(descriptor.fields));
		std::scoped_lock lock {logged_mutex};
		if (logged.size() < 256 && logged.insert(key).second) {
			LOGF("Warning: unsupported texture skipped (%s): addr=0x%010" PRIx64
			     " %ux%u depth=%u format=%u type=%u tile=%u base=%u last=%u max=%u numeric=%u "
			     "dimension=%u mip_mode=%u storage=%d heap=%d "
			     "dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
			     reason, address, width, height, static_cast<uint32_t>(descriptor.Depth()) + 1u,
			     static_cast<uint32_t>(descriptor.Format()),
			     static_cast<uint32_t>(descriptor.Type()), static_cast<uint32_t>(tile),
			     static_cast<uint32_t>(base_level), static_cast<uint32_t>(last_level),
			     static_cast<uint32_t>(max_mip), static_cast<uint32_t>(resource.numeric_class),
			     static_cast<uint32_t>(resource.dimension), static_cast<uint32_t>(resource.mip_mode),
			     storage ? 1 : 0, resource.heap ? 1 : 0, descriptor.fields[0],
			     descriptor.fields[1], descriptor.fields[2], descriptor.fields[3],
			     descriptor.fields[4], descriptor.fields[5], descriptor.fields[6],
			     descriptor.fields[7]);
		}
		return {.layout = vk::ImageLayout::eGeneral};
	};
	if ((!multisampled && base_level > last_level) ||
	    (multisampled &&
	     (base_level != 0 || last_level == 0 || last_level > 3 || max_mip != last_level ||
	      !msaa_tile || (descriptor.MsaaDepth() && !depth_tile) ||
	      (!msaa_array && (descriptor.Depth() != 0 || descriptor.BaseArray5() != 0))))) {
		return unsupported("mip view");
	}
	const auto samples = multisampled ? 1u << last_level : 1u;
	const auto depth          = static_cast<uint32_t>(descriptor.Depth()) + 1u;
	const auto format         = ShaderRecompiler::IR::ReadsDepthBits(resource)
	                                ? Prospero::BufferFormat::k16UNorm
	                                : descriptor.Format();
	const auto surface_format = TextureGetSurfaceFormatInfo(format);
	const bool sampled_numeric_class =
	    storage || resource.numeric_class ==
	                   Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	if (!storage && resource.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled &&
	    !sampled_numeric_class) {
		return unsupported("numeric class");
	}

	const bool    volume       = type == Prospero::ImageType::kColor3D;
	const bool    layered      = type == Prospero::ImageType::kColor1DArray ||
	                             type == Prospero::ImageType::kColor2DArray ||
	                             type == Prospero::ImageType::kColor2DMsaaArray;
	auto          image_layers = layered ? depth : 1u;
	// A cube holds six faces even when DEPTH, its last face slice, ends before them (Teardown's
	// sky cube has DEPTH 0).
	if (descriptor.Type() == Prospero::ImageType::kCube) {
		image_layers = std::max(image_layers, 6u);
	}
	auto          view_base    = static_cast<uint32_t>(base_level);
	const auto pixel_format = SampledDepthCompareFormat(format, resource.depth_compare).value_or(surface_format.vk_format);
	const auto view_format =
	    storage ? StorageViewFormat(resource, format, pixel_format) : pixel_format;
	const auto              block_bytes = Prospero::BlockCompressedBytesPerBlock(format);
	TextureCache::ImageDesc desc {};
	desc.info.data         = {address, 0};
	desc.info.pixel_format = pixel_format;
	desc.info.guest_format = format;
	desc.info.type         = TextureBaseType(type);
	desc.info.extent       = {width, height, volume ? depth : 1u};
	desc.info.resources    = {levels, image_layers};
	desc.info.bytes_per_block =
	    block_bytes != 0 ? block_bytes : Prospero::NumBytesPerElement(format);
	desc.info.samples   = samples;
	desc.info.tile_mode = tile;
	if (!resource.r128 && descriptor.MetaCompress() && tile != Prospero::TileMode::kDepth) {
		desc.info.metadata.kind = ImageMetadataKind::Dcc;
	}
	// A T# whose layout cannot be computed binds nothing instead of failing the frame: image-heap
	// rows holding stray words (The Last of Us Part I), and stray T#s bound directly (Uncharted).
	// Single-level depth formats in depth tiling take the depth-plane layout, which has no volumes;
	// anything else in depth tiling (a stray word decoded as format 170) is checked like the rest.
	TileTextureElementLayout element {};
	if (!TileGetTextureElementLayout(format, element)) {
		return unsupported("format");
	}
	const bool depth_plane =
	    tile == Prospero::TileMode::kDepth && desc.info.IsDepth() && levels == 1u;
	if (samples == 1u && depth_plane && volume) {
		return unsupported("depth volume");
	}
	if (samples == 1u && desc.info.IsTiled() && !depth_plane) {
		TileSurfaceLayout            surface {};
		std::array<TileMipLayout, 16> mips {};
		const TileSurfaceDescription check {format,
		                                    tile,
		                                    volume ? TileSurfaceDimension::Dim3D
		                                           : TileSurfaceDimension::Dim2D,
		                                    width,
		                                    height,
		                                    volume ? depth : 1u,
		                                    levels,
		                                    image_layers};
		if (!TileGetTiledTextureLayout(check, surface, mips.data())) {
			return unsupported("tiled layout");
		}
	}
	// The view starts at BASE_ARRAY in every dimension but 3D.
	if (resource.dimension != ShaderRecompiler::Decoder::ImageDimension::Dim3D &&
	    descriptor.BaseArray5() >= image_layers) {
		return unsupported("array base");
	}
	if (levels > physical_levels) {
		if (!ResolveTextureMipView(desc.info, physical_levels,
		                           !resource.r128 && descriptor.MetaCompress(), view_levels,
		                           view_base)) {
			// The layout stores no mip past MAX_MIP here, so a view starting in the chain ends at
			// MAX_MIP; dynamic-mip shaders still count mips up to LAST_LEVEL.
			if (base_level >= physical_levels ||
			    resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic) {
				// A view past the stored levels (Uncharted: Legacy of Thieves: base 3 of a
				// one-level 480x270 layout) samples the last stored level instead of stopping.
				static std::mutex                   mip_logged_mutex;
				static std::unordered_set<uint64_t> mip_logged;
				std::scoped_lock                    lock {mip_logged_mutex};
				if (mip_logged.size() < 256 && mip_logged.insert(address).second) {
					LOGF("Warning: texture mip view past its stored levels clamped: addr=0x%010" PRIx64
					     " base=%u last=%u max=%u extent=%ux%ux%u tile=%u dynamic=%d\n",
					     address, base_level, last_level, max_mip, width, height, depth,
					     static_cast<uint32_t>(tile),
					     resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic ? 1 : 0);
				}
			}
			view_base                  = std::min<uint32_t>(base_level, physical_levels - 1u);
			view_levels                = physical_levels - view_base;
			desc.info.resources.levels = physical_levels;
			desc.info.data.size        = 0;
			desc.info.UpdateSize();
		}
	} else {
		desc.info.UpdateSize();
	}
	DropUnusedLevels(texture_cache, desc, storage, view_base);
	// Image heaps keep the descriptors of unmapped textures, which PS5 never samples, whatever
	// their layout.
	if (resource.heap && !m_context.IsMapped(address, desc.info.data.size)) {
		// PPSA31246: streamed textures keep their descriptor while some of their pages are
		// unmapped and clamp their LOD to the resident mips. KYTY_HEAP_PARTIAL_MAP=1 samples a
		// partly mapped texture, whose unmapped pages read as zeros.
		static const bool partial = [] {
			const char* text = std::getenv("KYTY_HEAP_PARTIAL_MAP");
			return text != nullptr && *text != '0';
		}();
		const bool any = m_context.IsAnyMapped(address, desc.info.data.size);
		static std::atomic<uint32_t> logged {0};
		if (any && logged.fetch_add(1u, std::memory_order_relaxed) < 64u) {
			LOGF("ImageHeap: partly mapped texture %s addr=0x%010" PRIx64 " size=0x%" PRIx64
			     " %ux%u levels=%u format=%s\n",
			     partial ? "sampled" : "skipped", address, desc.info.data.size, width, height,
			     desc.info.resources.levels, vk::to_string(desc.info.pixel_format).c_str());
		}
		if (!partial || !any) {
			return {.layout = vk::ImageLayout::eGeneral};
		}
	}
	const auto alignment = desc.info.DataAlignment();
	if (desc.info.data.size == 0 || alignment == 0 || !desc.info.data.Valid() ||
	    (address & (static_cast<uint64_t>(alignment) - 1u)) != 0) {
		// The texture cache cannot place a layout of no size or off its tiling alignment
		// (Uncharted: Legacy of Thieves), nor one whose address is not guest memory (a stray T#
		// in the same game). Bind nothing, as for a null descriptor, and report the
		// descriptor once so the layout can be supported.
		static std::mutex                   logged_mutex;
		static std::unordered_set<uint64_t> logged;
		const auto key = address ^ (static_cast<uint64_t>(tile) << 56u) ^
		                 (static_cast<uint64_t>(desc.info.pixel_format) << 40u);
		std::scoped_lock lock {logged_mutex};
		if (logged.size() < 256 && logged.insert(key).second) {
			LOGF("Warning: unsupported texture layout skipped: addr=0x%010" PRIx64 " size=0x%" PRIx64
			     " alignment=0x%x %ux%ux%u layers=%u levels=%u base=%u tile=%u format=%s "
			     "storage=%d heap=%d dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
			     address, desc.info.data.size, alignment, width, height, desc.info.extent.depth,
			     desc.info.resources.layers, desc.info.resources.levels, base_level,
			     static_cast<uint32_t>(tile), vk::to_string(desc.info.pixel_format).c_str(),
			     storage ? 1 : 0, resource.heap ? 1 : 0, descriptor.fields[0],
			     descriptor.fields[1], descriptor.fields[2], descriptor.fields[3],
			     descriptor.fields[4], descriptor.fields[5], descriptor.fields[6],
			     descriptor.fields[7]);
		}
		return {.layout = vk::ImageLayout::eGeneral};
	}
	// A stray T# can have a valid layout and an absurd size (Uncharted: Legacy of Thieves: 1280x720
	// with 8065 layers, about 40 GB), and creating its image stops the emulator. A texture this big
	// whose memory the game never mapped in full is not a real one.
	constexpr uint64_t MaxUnmappedTextureSize = uint64_t {256} << 20u;
	if (desc.info.data.size > MaxUnmappedTextureSize &&
	    !m_context.IsMapped(address, desc.info.data.size)) {
		return unsupported("larger than its mapped memory");
	}
	if (storage) {
		ValidateStorageTexture(resource, descriptor, desc.info.data.size);
	}
	if (!resource.r128 && descriptor.MetaCompress() && tile != Prospero::TileMode::kDepth) {
		TileSizeAlign metadata_size {};
		(void)TileGetDccSize(width, height, volume ? depth : image_layers,
		                     desc.info.bytes_per_block, physical_levels, tile, metadata_size,
		                     std::countr_zero(samples));
		desc.info.metadata.range         = {descriptor.MetaAddr() << 8u, metadata_size.size};
		desc.info.metadata.dcc_alpha_msb = descriptor.DccAlphaPos();
		// DCC whose metadata address is not guest memory: a stray heap row binds nothing; any
		// other T# is read as uncompressed (The Last of Us Part I exited "invalid color
		// metadata" in gameplay).
		if (!GuestRange {desc.info.metadata.range.address,
		                 std::max<uint64_t>(desc.info.metadata.range.size, 1)}.Valid()) {
			static std::atomic<uint32_t> logged {0};
			if (logged.fetch_add(1u, std::memory_order_relaxed) < 32u) {
				LOGF("Warning: texture DCC metadata address invalid (%s): addr=0x%010" PRIx64
				     " meta=0x%010" PRIx64 " %ux%u format=%u tile=%u\n",
				     resource.heap ? "heap row skipped" : "read uncompressed", address,
				     desc.info.metadata.range.address, width, height,
				     static_cast<uint32_t>(format), static_cast<uint32_t>(tile));
			}
			if (resource.heap) {
				return {.layout = vk::ImageLayout::eGeneral};
			}
			desc.info.metadata = {};
		}
	}
	desc.view_info = TextureViewInfo(resource, descriptor, view_format, surface_format, storage,
	                                 view_levels, desc.info.resources.layers);
	desc.view_info.base_level = view_base;
	desc.type = storage ? TextureCache::BindingType::Storage : TextureCache::BindingType::Texture;
	desc.heap = resource.heap;

	TextureCache::NoteImageOrigin(storage ? "storage" : "texture", descriptor.fields, 8);
	auto id = texture_cache.FindImage(desc);
	if (!id) {
		// Another extent at the address holds it; the heap retries once an image is created.
		return {.desc = std::move(desc), .layout = vk::ImageLayout::eGeneral};
	}
	auto*      image               = &texture_cache.GetImage(id);
	const bool stencil_association = static_cast<bool>(image->depth_id);
	if (stencil_association) {
		id    = image->depth_id;
		image = &texture_cache.GetImage(id);
	} else if (image->info.IsDepth()) {
		if (storage) {
			EXIT("depth target cannot be bound as a storage image\n");
		}
		ValidateSampledDepthBinding(resource, descriptor, *image, pixel_format,
		                            desc.info.data.size);
	} else if (storage) {
		ValidateStorageColorView(image->info.pixel_format, view_format, descriptor.DstSelXYZW());
	} else {
		// Set after FindImage, whose metadata clears need the attachment-capable format.
		desc.view_info.format = SampledViewFormat(m_context.GetGraphics(), format, pixel_format,
		                                          resource.skip_degamma);
		(void)SelectSampledColorView(image->info.pixel_format, desc.view_info.format,
		                             descriptor.DstSelXYZW());
	}
	return {id, nullptr, std::move(desc)};
}

static vk::Sampler NativeSampler(RenderContext&                       context,
                                 const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                 uint32_t index,
                                 const ShaderRecompiler::IR::DescriptorValue& value) {
	auto        descriptor = DecodeNativeDescriptor<ShaderSamplerResource>(value);
	const auto& sampler = program.info.samplers[index];
	if (!sampler.depth_compare) {
		descriptor.fields[0] &= ~(0x7u << 12u);
	}
	if (sampler.force_point_filtering) {
		descriptor.SetPointFiltering();
	}
	return context.GetSamplerCache().GetSampler(descriptor, sampler.integer_border);
}

static vk::DescriptorBufferInfo NativeUpload(RenderContext&            context,
                                             std::span<const uint32_t> data,
                                             PreparedBindings::Upload& last) {
	EXIT_IF(data.empty());
	KYTY_HOST_SCOPE("desc.upload");
	auto& buffer = context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
	if (!DrawReuse::BindReuseEnabled()) {
		const auto offset = buffer.Copy(data.data(), data.size_bytes(), 256);
		return {buffer.Handle(), offset, data.size_bytes()};
	}
	// A copy of this tick at most an eighth of a lap ago is nearly a lap ahead of the ring's writes.
	const auto tick = context.GetCommandScheduler().CurrentTick();
	if (last.tick == tick && buffer.Position() - last.position <= buffer.Size() / 8 &&
	    std::ranges::equal(last.data, data)) {
		DrawReuse::g_binds.uploads_kept++;
		return last.buffer;
	}
	DrawReuse::g_binds.uploads++;
	const auto offset = buffer.Copy(data.data(), data.size_bytes(), 256);
	last.data.assign(data.begin(), data.end());
	last.buffer = vk::DescriptorBufferInfo {buffer.Handle(), offset, data.size_bytes()};
	// Making room may have submitted the tick; then the copy belongs to the new one.
	last.tick     = context.GetCommandScheduler().CurrentTick();
	last.position = buffer.Position();
	return last.buffer;
}

void RenderExecutor::BindImage(ImageId id, bool storage) {
	if (!id) {
		return;
	}
	auto& image = m_context.GetTextureCache().GetImage(id);
	if (image.binding.is_bound) {
		image.binding.force_general |= image.binding.shader_write != storage;
	}
	image.binding.is_bound = true;
	image.binding.shader_write |= storage;
	m_bound_images.push_back(id);
}

void RenderExecutor::BindRenderTarget(ImageId id) {
	auto& image             = m_context.GetTextureCache().GetImage(id);
	image.binding.is_target = true;
	m_bound_images.push_back(id);
}

void RenderExecutor::ResetBindings() {
	for (const auto id: m_bound_images) {
		m_context.GetTextureCache().m_slot_images[id].binding = {};
	}
	m_bound_images.clear();
}

// KYTY_INSPECT_SHADERS=<hex hash>[,...]: log everything those shaders are given: user SGPRs, the
// words the CPU walker read, buffers and raw pointers with their first dwords, textures, samplers,
// and the state of their draws. Only during an F9 trace, unless KYTY_INSPECT_ALWAYS=1 logs every
// use, up to KYTY_INSPECT_MAX stages (default 500) per save of the switch file.
bool InspectingShader(uint64_t hash) {
	static thread_local LiveSwitches::HashList hashes("KYTY_INSPECT_SHADERS");
	static thread_local LiveSwitches::Flag     always("KYTY_INSPECT_ALWAYS");
	return hash != 0 && hashes.Contains(hash) && (always.Value() || TextureCacheTraceActive());
}

bool SkippingWork(uint64_t hash) {
	static thread_local LiveSwitches::HashList hashes("KYTY_SKIP_WORK");
	return hash != 0 && hashes.Contains(hash);
}

void RenderExecutor::InspectBindings(const ShaderStageRuntime& runtime,
                                     const PreparedBindings&   prepared) {
	const auto& program  = runtime.module->info;
	const auto& snapshot = *runtime.resources;
	if (!TextureCacheTraceActive()) {
		static thread_local LiveSwitches::Cached<uint64_t> limit([] {
			return LiveSwitches::Number("KYTY_INSPECT_MAX", 500);
		});
		static uint64_t logged     = 0;
		static uint32_t generation = UINT32_MAX;
		if (const auto current = LiveSwitches::Generation(); current != generation) {
			generation = current;
			logged     = 0;
		}
		if (logged >= limit.Value()) return;
		logged++;
	}
	const auto words = [](std::span<const uint32_t> values, size_t limit) {
		std::string text;
		for (const auto value: values.first(std::min(values.size(), limit))) {
			text += fmt::format(" {:08x}", value);
		}
		if (values.size() > limit) text += " ...";
		return text;
	};
	auto&      cache  = m_context.GetBufferCache();
	const auto memory = [&](uint64_t address, uint64_t size) -> std::string {
		std::array<uint32_t, 16> data {};
		const auto bytes = std::min<uint64_t>(size & ~uint64_t {3}, sizeof(data));
		if (bytes == 0) return " empty";
		if (!m_context.IsMapped(address, bytes) ||
		    !Libs::LibKernel::Memory::TryReadBacking(address, data.data(), bytes)) {
			return " unmapped";
		}
		// The words are the CPU's view; what the GPU wrote may be newer.
		std::string text = cache.IsRegionGpuModified(address, bytes) ? " gpu" : " cpu";
		if (!cache.IsRegionRegistered(address, bytes)) text += " unbacked";
		return text + ":" + words(std::span<const uint32_t>(data).first(bytes / 4), data.size());
	};
	LOGF("Inspect: shader=%016" PRIx64 " stage=%u frame=%u user:%s\n", program.shader_hash,
	     static_cast<uint32_t>(program.stage),
	     static_cast<uint32_t>(m_context.GetGpu().GetFrameNum()),
	     words(snapshot.user_data, 32).c_str());
	if (!snapshot.flattened_srt.empty()) {
		LOGF("Inspect:   srt n=%zu:%s\n", snapshot.flattened_srt.size(),
		     words(snapshot.flattened_srt, 512).c_str());
	}
	const auto pointer = [&](const char* kind, std::span<const uint32_t> source, uint32_t low,
	                         uint32_t high) {
		if (low >= source.size() || high >= source.size()) return;
		const auto address = source[low] | (uint64_t {source[high] & 0xffffu} << 32u);
		LOGF("Inspect:   pointer %s[%u] addr=0x%012" PRIx64 "%s\n", kind, low, address,
		     memory(address, 64).c_str());
	};
	for (const auto [low, high]: program.info.address_bases) {
		pointer("srt", snapshot.flattened_srt, low, high);
	}
	for (const auto [low, high]: program.info.user_address_bases) {
		pointer("user", snapshot.user_data, low, high);
	}
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		const auto& resource   = program.info.buffers[i];
		const auto  descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[i]);
		const uint64_t size    = BufferBindingSize(resource, descriptor);
		LOGF("Inspect:   buffer[%u] %s addr=0x%012" PRIx64 " size=0x%" PRIx64
		     " stride=%u records=%u%s\n",
		     i, resource.written ? "rw" : "ro", static_cast<uint64_t>(descriptor.Base48()), size,
		     static_cast<uint32_t>(descriptor.Stride()),
		     static_cast<uint32_t>(descriptor.NumRecords()),
		     memory(descriptor.Base48(), size).c_str());
	}
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		const auto& resource = program.info.images[i];
		const auto  raw      = words(snapshot.images[i].dwords, 8);
		const auto  id       = prepared.images[i].image_id;
		if (resource.heap || !id) {
			LOGF("Inspect:   image[%u] %s dwords:%s\n", i, resource.heap ? "table" : "null",
			     raw.c_str());
			continue;
		}
		const auto& image = m_context.GetTextureCache().GetImage(id);
		LOGF("Inspect:   image[%u] %s id=%u addr=0x%010" PRIx64 " size=0x%" PRIx64
		     " %s %ux%ux%u levels=%u layers=%u%s%s target=%d gpu-tick=%" PRIu64 " guest:%s dwords:%s\n",
		     i, resource.written ? "rw" : "ro", static_cast<uint32_t>(id.index),
		     image.info.data.address, image.info.data.size,
		     vk::to_string(image.info.pixel_format).c_str(), image.info.extent.width,
		     image.info.extent.height, image.info.extent.depth, image.info.resources.levels,
		     image.info.resources.layers, image.IsGpuModified() ? " gpu" : "",
		     image.IsCpuDirty() ? " cpu-dirty" : "", image.usage.render_target ? 1 : 0,
		     image.tick_gpu_written, memory(image.info.data.address, 64).c_str(), raw.c_str());
	}
	for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
		const auto& value = snapshot.samplers[program.info.samplers[i].snapshot_index];
		LOGF("Inspect:   sampler[%u] dwords:%s\n", i,
		     words(std::span<const uint32_t>(value.dwords).first(4), 4).c_str());
	}
}

// KYTY_FRESH_SHADERS=<hex hash>[,...]: before each use, upload again what those shaders read and
// the CPU owns (buffers, raw pointers, textures). If that changes the picture, a CPU write was
// missed and the GPU copy is stale. Memory the GPU wrote and texture tables are left alone.
void RenderExecutor::RefreshBindings(const ShaderStageRuntime& runtime,
                                     const PreparedBindings&   prepared) {
	const auto& program  = runtime.module->info;
	const auto& snapshot = *runtime.resources;
	auto&       cache    = m_context.GetBufferCache();
	const auto  refresh  = [&](uint64_t address, uint64_t size) {
		if (size != 0 && m_context.IsMapped(address, size)) cache.ForceCpuResync(address, size);
	};
	const auto pointer = [&](std::span<const uint32_t> source, uint32_t low, uint32_t high) {
		if (low >= source.size() || high >= source.size()) return;
		const auto address = source[low] | (uint64_t {source[high] & 0xffffu} << 32u);
		// Page by page, so that one the GPU wrote does not keep the others stale.
		const auto first = address & ~uint64_t {0xfff};
		for (uint64_t page = 0; page < 4; page++) {
			refresh(first + page * 0x1000, 0x1000);
		}
	};
	for (const auto [low, high]: program.info.address_bases) {
		pointer(snapshot.flattened_srt, low, high);
	}
	for (const auto [low, high]: program.info.user_address_bases) {
		pointer(snapshot.user_data, low, high);
	}
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		if (program.info.buffers[i].written) continue;
		const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[i]);
		const uint64_t size   = BufferBindingSize(program.info.buffers[i], descriptor);
		if (size <= (uint64_t {64} << 20u)) refresh(descriptor.Base48(), size);
	}
	auto& textures = m_context.GetTextureCache();
	for (const auto& binding: prepared.images) {
		if (!binding.image_id || binding.desc.type != TextureCache::BindingType::Texture) continue;
		auto& image = textures.GetImage(binding.image_id);
		if (image.IsGpuModified() || image.IsBufferModified()) continue;
		std::scoped_lock lock {textures.m_lock};
		image.MarkCpuDirty();
		textures.UntrackImage(binding.image_id);
	}
}

StageMemo* RenderExecutor::MemoOf(const PreparedBindings& prepared) {
	constexpr uint32_t Bits  = 8;
	size_t             stage = m_stage_memos.size();
	for (size_t i = 0; i < m_graphics_bindings.vertex.size(); i++) {
		if (&prepared == &m_graphics_bindings.vertex[i]) {
			stage = i;
		}
	}
	if (&prepared == &m_graphics_bindings.pixel) {
		stage = 3;
	} else if (&prepared == &m_compute_bindings) {
		stage = 4;
	}
	if (stage == m_stage_memos.size()) {
		return nullptr;
	}
	auto& memos = m_stage_memos[stage];
	if (memos.empty()) {
		memos.resize(size_t {1} << Bits);
	}
	// Slots name their shader, so two shaders may share a memo.
	return DrawFeatures::On(DrawFeatures::ShaderMemos)
	           ? &memos[(prepared.runtime->module->id * 0x9e3779b97f4a7c15ull) >> (64u - Bits)]
	           : &memos.front();
}

void RenderExecutor::PrepareBindings(const ShaderStageRuntime& runtime,
                                     PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(!runtime);
	const auto& program  = runtime.module->info;
	const auto& snapshot = *runtime.resources;
	prepared.runtime = &runtime;
	prepared.gds = {nullptr, 0, VK_WHOLE_SIZE};
	prepared.flattened_srt = {};
	prepared.shader_data_buffer = {};
	prepared.shared_memory = {};
	prepared.images.resize(program.info.images.size());
	prepared.image_sources.resize(program.info.images.size());
	prepared.samplers.clear();
	prepared.shader_data.clear();
	auto& resolve_cache = m_context.GetResolveCache();
	// Compute only: a draw's slow parts are in its SlowDraw line.
	const bool trace = &prepared == &m_compute_bindings && ::Common::FreezeTrace::Enabled();
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		auto& image = prepared.images[i];
		if (program.info.images[i].heap) {
			image = {};
			continue;
		}
		auto& source = prepared.image_sources[i];
		// ResolveTexture counts mip stats.
		if (m_lod_stats || source.module != runtime.module->id ||
		    source.value != snapshot.images[i] ||
		    !resolve_cache.Reuse(image.image_id, image.desc.stamp)) {
			source       = {snapshot.images[i], runtime.module->id};
			const auto start = trace ? std::chrono::steady_clock::now()
			                         : std::chrono::steady_clock::time_point {};
			auto binding = ResolveTexture(program.info.images[i], snapshot.images[i]);
			if (trace) {
				const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
				                    std::chrono::steady_clock::now() - start)
				                    .count();
				if (ns >= 1000000) {
					::Common::FreezeTrace::NoteEvent("compute-image", static_cast<uint64_t>(ns), 0,
					                                 binding.desc.info.data.address);
				}
			}
			binding.mip_views.swap(image.mip_views);
			binding.mip_views.clear();
			image = std::move(binding);
		}
		BindImage(image.image_id, image.desc.type == TextureCache::BindingType::Storage);
	}
	prepared.samplers.reserve(program.info.samplers.size());
	const auto level = BindingMemo::BindLevel();
	auto*      memo  = level != 0 ? MemoOf(prepared) : nullptr;
	for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
		const auto& value = snapshot.samplers[program.info.samplers[i].snapshot_index];
		if (memo == nullptr) {
			prepared.samplers.push_back(NativeSampler(m_context, program, i, value));
			continue;
		}
		// The cache keeps every sampler it made.
		auto&      slot = StageMemo::At(memo->samplers, i);
		const bool same = slot.module == runtime.module->id && slot.value == value;
		if (!same || level == 2) {
			const auto sampler = NativeSampler(m_context, program, i, value);
			if (same && slot.sampler != sampler) {
				BindingMemo::g_stats.binds_wrong++;
			}
			slot = {runtime.module->id, value, sampler};
		}
		(same ? BindingMemo::g_stats.samplers_kept : BindingMemo::g_stats.samplers_full)++;
		prepared.samplers.push_back(slot.sampler);
	}
	prepared.shader_data.reserve(program.bindings.ShaderDataDwords());
	for (const auto reg: program.info.user_data_registers) {
		prepared.shader_data.push_back(snapshot.user_data[reg - program.user_data_base]);
	}
	prepared.shader_data.resize(program.bindings.ShaderDataDwords());
	if (program.bindings.descriptor_counts[static_cast<size_t>(BindingKind::Gds)] != 0) {
		prepared.gds.buffer = m_context.GetBufferCache().GetGdsBuffer()->Handle();
	}
	if (InspectingShader(program.shader_hash)) {
		InspectBindings(runtime, prepared);
	}
	static thread_local LiveSwitches::HashList fresh("KYTY_FRESH_SHADERS");
	if (fresh.Contains(program.shader_hash)) {
		RefreshBindings(runtime, prepared);
	}
}

void RenderExecutor::FindBuffers(std::span<PreparedBindings* const> stages) {
	KYTY_PROFILER_FUNCTION();
	auto& cache = m_context.GetBufferCache();
	// A V# whose address is not guest memory (Jedi: Survivor's ray tracing geometry build) binds
	// nothing, as for a null descriptor. The first few log what the shader was given.
	const auto report_stray = [&](const PreparedBindings& prepared, uint32_t resource,
	                              uint64_t address, uint64_t size) {
		static std::atomic<uint32_t> reported {0};
		if (reported.fetch_add(1, std::memory_order_relaxed) >= 8) return;
		LOGF("Warning: buffer at an invalid address bound as null: shader=%016" PRIx64
		     " buffer=%u addr=0x%012" PRIx64 " size=0x%" PRIx64 "\n",
		     prepared.runtime->module->info.shader_hash, resource, address, size);
		InspectBindings(*prepared.runtime, prepared);
		uint32_t count = 0;
		for (const auto [read_address, read_size]:
		     prepared.runtime->resources->specialization_reads) {
			if (++count > 32) break;
			std::array<uint32_t, 32> data {};
			const auto bytes = std::min<uint64_t>(read_size & ~uint64_t {3}, sizeof(data));
			std::string text;
			if (bytes != 0 && m_context.IsMapped(read_address, bytes) &&
			    Libs::LibKernel::Memory::TryReadBacking(read_address, data.data(), bytes)) {
				text = cache.IsRegionGpuModified(read_address, bytes) ? " gpu:" : " cpu:";
				for (uint64_t i = 0; i < bytes / 4; i++) text += fmt::format(" {:08x}", data[i]);
			}
			LOGF("Stray buffer:   read addr=0x%012" PRIx64 " size=0x%" PRIx64 "%s\n",
			     static_cast<uint64_t>(read_address), static_cast<uint64_t>(read_size),
			     text.c_str());
		}
	};
	for (auto* stage: stages) {
		auto&       prepared = *stage;
		const auto& program  = prepared.runtime->module->info;
		const auto& snapshot = *prepared.runtime->resources;
		const auto& layout   = program.bindings;
		prepared.buffer_sources.resize(layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)]);
		if (layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)] == 0) {
			continue;
		}
		const auto level = BindingMemo::BufferLevel();
		auto*      memo  = level != 0 ? MemoOf(prepared) : nullptr;
		for (uint32_t resource = 0; resource < program.info.buffers.size(); ++resource) {
			const auto& metadata = program.info.buffers[resource];
			if (metadata.descriptor_index == UINT32_MAX) continue;
			auto& source = prepared.buffer_sources[metadata.descriptor_index];
			auto* slot   = memo != nullptr ? &StageMemo::At(memo->buffers, resource) : nullptr;
			const bool same = slot != nullptr && slot->module == prepared.runtime->module->id &&
			                  slot->value == snapshot.buffers[resource];
			if (same) {
				BindingMemo::g_stats.ranges_kept++;
				if (level == 1) {
					if (slot->found == cache.BufferChanges()) {
						BindingMemo::g_stats.finds_kept++;
					} else {
						slot->source.id = cache.EnsureBuffer(slot->source.address, slot->source.size);
						slot->found     = cache.BufferChanges();
					}
					source = slot->source;
					continue;
				}
			} else if (slot != nullptr) {
				BindingMemo::g_stats.ranges_full++;
				slot->module = 0; // Until the end of the loop, which not every buffer reaches.
				slot->bound  = false;
			}
			const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[resource]);
			const auto address = descriptor.Base48();
			auto size = BufferBindingSize(metadata, descriptor);
			if (address == 0 || size == 0) {
				source = {};
				continue;
			}
			const auto requested = size;
			// Clamped sizes depend on what is mapped.
			const bool clamped = descriptor.NumRecords() == UINT32_MAX || size >= (uint64_t {1} << 30u);
			if (!GuestRange {address, 1}.Valid()) {
				report_stray(prepared, resource, address, requested);
				source = {};
				continue;
			}
			if (descriptor.NumRecords() == UINT32_MAX) {
				if (program.info.buffers[resource].written) {
					// Sentinel write ranges end before tables captured by any bound stage.
					for (const auto* reader: stages) {
						for (const auto [read_address, read_size]: reader->runtime->resources->specialization_reads) {
							if (read_size == 0) continue;
							if (read_address > address) {
								size = std::min(size, read_address - address);
							} else if (address - read_address < read_size) {
								EXIT("scalar resource reads overlap a shader buffer write\n");
							}
						}
					}
				}
				//  PPSA15246
				const auto& graphics = m_context.GetGraphics();
				const auto  limit =
				    uint64_t {graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange} -
				    (graphics.StorageMinAlignment() - 1);
				size = Libs::LibKernel::Memory::ClampRangeSize(
				    address, std::min({size, uint64_t {256} * 1024 * 1024, limit}));
			} else if (size >= (uint64_t {1} << 30u)) {
				//  PPSA18026
				// Finite descriptors can span sparse PRT holes; oversized pool windows are mapped
				// in pieces, so they end at their last committed range.
				size = Libs::LibKernel::Memory::ClampRangeSize(address, size, true);
			}
			if (size == 0) {
				report_stray(prepared, resource, address, requested);
				source = {};
				continue;
			}
			if (slot == nullptr) {
				source = {address, size, cache.FindBuffer(address, size)};
				continue;
			}
			if (same && (slot->source.address != address || slot->source.size != size ||
			             (slot->found == cache.BufferChanges() && !cache.HoldsRange(address, size)))) {
				BindingMemo::g_stats.buffers_wrong++;
			}
			source = {address, size, cache.EnsureBuffer(address, size)};
			if (!clamped) {
				slot->module = prepared.runtime->module->id;
				slot->value  = snapshot.buffers[resource];
				slot->source = source;
				slot->found  = cache.BufferChanges();
			}
		}
	}
}

void RenderExecutor::RebindBuffers(PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	KYTY_HOST_SCOPE("desc.rebind-buffers");
	const auto& program  = prepared.runtime->module->info;
	const auto& snapshot = *prepared.runtime->resources;
	const auto& layout   = program.bindings;

	prepared.buffers.resize(layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)]);
	std::fill(prepared.shader_data.begin() + layout.memory_offset_dword,
	          prepared.shader_data.end(), 0);
	auto pack_memory_offset = [&](uint32_t index, uint32_t offset) {
		const auto dword = layout.memory_offset_dword + index / 4u;
		const auto shift = (index % 4u) * 8u;
		prepared.shader_data[dword] |= offset << shift;
	};
	const auto level = BindingMemo::BufferLevel();
	auto*      memo  = level != 0 ? MemoOf(prepared) : nullptr;
	auto&      cache = m_context.GetBufferCache();
	auto       stamp = memo != nullptr ? cache.CurrentReadStamp() : BindingMemo::ReadStamp {};
	// FindBuffers left the slot of each buffer whose descriptor gives its range.
	const auto bind = [&](uint32_t i, uint32_t& buffer_offset) {
		const auto& resource = program.info.buffers[i];
		const auto& source   = prepared.buffer_sources[resource.descriptor_index];
		auto*       slot     = memo != nullptr && i < memo->buffers.size() ? &memo->buffers[i] : nullptr;
		if (slot == nullptr || !stamp.usable || resource.written || source.size == 0 ||
		    slot->module != prepared.runtime->module->id || slot->source.address != source.address ||
		    slot->source.size != source.size) {
			const auto info = NativeStorageBuffer(m_context, source, resource, buffer_offset);
			if (memo != nullptr) {
				BindingMemo::g_stats.buffers_full++;
				stamp = cache.CurrentReadStamp();
			}
			return info;
		}
		const bool same = slot->bound && slot->stamp == stamp && cache.RepeatRead(slot->answer);
		if (same && level == 1) {
			BindingMemo::g_stats.buffers_kept++;
			buffer_offset = slot->offset;
			return slot->info;
		}
		const auto info = NativeStorageBuffer(m_context, source, resource, buffer_offset);
		// The stamp first: the answer is checked against what holds now, at or after the stamp.
		stamp             = cache.CurrentReadStamp();
		const auto answer = cache.RepeatableRead(source.address, source.size, ReadsTexels(resource));
		if (!same) {
			BindingMemo::g_stats.buffers_full++;
		} else if (slot->info.buffer == info.buffer && slot->info.offset == info.offset &&
		           slot->info.range == info.range && slot->offset == buffer_offset) {
			BindingMemo::g_stats.buffers_kept++;
		} else if (slot->answer.copy && answer.copy) {
			BindingMemo::g_stats.copied_again++;
		} else {
			BindingMemo::g_stats.buffers_wrong++;
		}
		slot->bound  = answer.buffer != nullptr;
		slot->stamp  = stamp;
		slot->answer = answer;
		slot->info   = info;
		slot->offset = buffer_offset;
		return info;
	};
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		const auto index = program.info.buffers[i].descriptor_index;
		if (index == UINT32_MAX) continue;
		uint32_t buffer_offset  = 0;
		prepared.buffers[index] = bind(i, buffer_offset);
		pack_memory_offset(index, buffer_offset);
		// Null bindings allow 0 bytes, not the shared null buffer's 16, so no store reaches it.
		prepared.shader_data[layout.MemorySizeDword() + index] =
		    static_cast<uint32_t>(prepared.buffer_sources[index].size + buffer_offset);
	}
	if (layout.descriptor_counts[static_cast<size_t>(BindingKind::FlattenedSrt)] != 0) {
		prepared.flattened_srt = NativeUpload(m_context, snapshot.flattened_srt, prepared.srt_upload);
	}
	if (layout.descriptor_counts[static_cast<size_t>(BindingKind::ShaderData)] != 0) {
		prepared.shader_data_buffer = NativeUpload(m_context, prepared.shader_data, prepared.data_upload);
	}
}

void RenderExecutor::RebindImages(PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	const auto& program       = prepared.runtime->module->info;
	const auto& snapshot      = *prepared.runtime->resources;
	auto&       images        = prepared.images;
	auto&       texture_cache = m_context.GetTextureCache();
	auto*       memo          = BindingMemo::BindLevel() != 0 ? MemoOf(prepared) : nullptr;
	// Acquire each view before a later overlapping descriptor can replace its image.
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		if (!images[i].image_id) continue;
		auto& old_image = texture_cache.m_slot_images[images[i].image_id];
		if (!old_image.registered || old_image.binding.needs_rebind) {
			old_image.binding = {};
			images[i] = ResolveTexture(program.info.images[i], snapshot.images[i]);
			BindImage(images[i].image_id,
			          images[i].desc.type == TextureCache::BindingType::Storage);
		}
		auto& binding = images[i];
		binding.mip_views.clear();
		const auto& resource = program.info.images[i];
		if (resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic) {
			EXIT_IF(resource.mip_count == 0u ||
			        resource.mip_count != binding.desc.view_info.level_count);
			binding.mip_views.reserve(resource.mip_count);
			for (uint32_t mip = 0; mip < resource.mip_count; mip++) {
				auto desc = binding.desc;
				desc.view_info.base_level += mip;
				desc.view_info.level_count = 1;
				// The shader selects the mip after applying the guest minimum LOD.
				desc.view_info.min_lod = 0;
				binding.mip_views.push_back(texture_cache.FindTexture(binding.image_id, desc));
			}
			binding.image_view = binding.mip_views.front();
		} else {
			vk::ImageView known = nullptr;
			if (memo != nullptr) {
				// Resolving the texture again clears the binding's view, so a view still there is the
				// one found for this description.
				const auto& slot = StageMemo::At(memo->views, i);
				if (binding.image_view != nullptr && slot.view == binding.image_view &&
				    slot.serial == texture_cache.m_slot_images[binding.image_id].serial) {
					known = slot.view;
				}
			}
			binding.image_view = texture_cache.FindTexture(binding.image_id, binding.desc, known);
			if (memo != nullptr) {
				memo->views[i] = {texture_cache.m_slot_images[binding.image_id].serial,
				                  binding.image_view};
			}
		}
	}
}

void RenderExecutor::PrepareGraphicsBindings(std::span<PreparedBindings* const> stages,
                                             DrawTargets&                       targets) {
	bool uses_dma        = false;
	bool uses_image_heap = false;
	FindBuffers(stages);
	for (auto* stage: stages) {
		uses_dma |= stage->runtime->module->info.info.uses_dma;
		uses_image_heap |= stage->runtime->module->info.info.uses_image_heap;
	}
	if (uses_dma) {
		m_context.PrepareBda();
	}
	if (uses_image_heap) {
		m_context.GetImageHeap().Rebind(*this);
	}
	for (auto* stage: stages) {
		RebindImages(*stage);
	}
	auto& cache = m_context.GetTextureCache();
	for (auto& target: std::span {targets.colors, targets.color_count}) {
		EXIT_IF(!target.image_id);
		auto& old_image = cache.m_slot_images[target.image_id];
		if (!old_image.registered || old_image.binding.needs_rebind) {
			old_image.binding = {};
			target.desc.view_info.base_level = target.guest_mip_level;
			target.desc.view_info.base_layer = target.guest_array_layer;
			target.image_id = cache.FindImage(target.desc);
			BindRenderTarget(target.image_id);
		}
	}
	// A sampled view can grow the depth image into a larger one at the same address.
	if (auto& depth = targets.depth; depth.image_id) {
		auto& old_image = cache.m_slot_images[depth.image_id];
		if (!old_image.registered || old_image.binding.needs_rebind) {
			old_image.binding = {};
			// FindImage adds the layer it finds the array at again.
			depth.desc.view_info.base_layer -= depth.desc.image_layer;
			depth.image_id    = cache.FindImage(depth.desc);
			BindRenderTarget(depth.image_id);
			// Depth found again from a color copy frees the image a binding of this draw holds.
			// The shader reads the depth bytes through a format no depth view provides, so the
			// two images cannot both own the address, and finding the texture again would free
			// the depth target. The freed copy holds what the draw should read: keep it until
			// the draw is recorded.
			for (auto* stage: stages) {
				for (const auto& binding: stage->images) {
					auto* bound = cache.m_slot_images.try_get(binding.image_id);
					if (!binding.image_id) {
						continue;
					}
					if (bound == nullptr) {
						EXIT("TextureCache: depth target rediscovery destroyed a bound image\n");
					}
					if (bound->registered && !bound->binding.needs_rebind) {
						continue;
					}
					bound->binding.keep_replaced = 8;
					static std::atomic<uint32_t> logged {0};
					if (logged.fetch_add(1, std::memory_order_relaxed) < 32u) {
						LOGF("DepthFeedback: draw samples a copy of its depth target addr=0x%016" PRIx64
						     " copy=%s %ux%u layers=%u target=%s layers=%u storage=%d\n",
						     bound->info.data.address,
						     vk::to_string(bound->info.pixel_format).c_str(),
						     bound->info.extent.width, bound->info.extent.height,
						     bound->info.resources.layers,
						     vk::to_string(depth.desc.info.pixel_format).c_str(),
						     depth.desc.info.resources.layers, bound->binding.shader_write ? 1 : 0);
					}
				}
			}
		}
	}
	// Discovery can read back PS5 metadata and submit the scheduler. Reserve draw buffers only
	// after image identities are final; attachment layout transitions follow buffer alias copies.
	for (auto* stage: stages) {
		RebindBuffers(*stage);
	}
}

void RenderExecutor::CommitBindings(CommandBuffer&                     buffer,
                                    vk::PipelineBindPoint              pipeline_bind_point,
                                    const PipelineCache::Pipeline&     pipeline,
                                    std::span<PreparedBindings* const> prepared_bindings) {
	KYTY_PROFILER_FUNCTION();
	size_t                         image_descriptor_count = 0;
	ShaderRecompiler::IR::PushData push_data;
	bool                           has_push_data = false;
	for (const auto* prepared: prepared_bindings) {
		const auto& program = prepared->runtime->module->info;
		for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
			const auto index = std::countr_zero(mask);
			const auto count = program.bindings.descriptor_counts[index];
			if (index >= ShaderRecompiler::IR::FirstImageBinding &&
			    index <= static_cast<size_t>(BindingKind::Samplers)) {
				image_descriptor_count += count;
			}
		}
		EXIT_IF(!(pipeline.push_stages & NativeShaderStage(program.stage)));
	}
	m_table_check.Begin(
	    prepared_bindings.empty() ? 0 : prepared_bindings.front()->runtime->module->info.shader_hash,
	    prepared_bindings.size() < 2
	        ? 0
	        : prepared_bindings.back()->runtime->module->info.shader_hash);
	const auto bind_draw_pipeline = [&] {
		if (pipeline_bind_point == vk::PipelineBindPoint::eGraphics &&
		    PipelineFirstEnabled(PipelineFirstDraw) &&
		    m_context.GetCommandScheduler().GetDynamicState().TakePipelineBind(pipeline.pipeline)) {
			buffer.Stream().bindPipeline(pipeline_bind_point, pipeline.pipeline);
		}
	};
	bind_draw_pipeline();
	if (pipeline.uses_image_heap) {
		m_context.GetImageHeap().Commit(
		    buffer, pipeline_bind_point, pipeline.pipeline_layout,
		    pipeline.joined ? PartImageHeapSet : ShaderRecompiler::IR::ImageHeapSet);
		// Binds again only if the heap's upload moved to another command buffer.
		bind_draw_pipeline();
	}
	// Taken after the heap's upload, which can submit the command buffer when its ring is full.
	const auto vk_buffer = buffer.Stream();
	m_descriptor_images.resize(image_descriptor_count);
	m_descriptor_writes.clear();
	size_t image_cursor = 0;
	std::array<vk::DescriptorBufferInfo, 2> address_buffers;

	for (auto* prepared: prepared_bindings) {
		const auto& program     = prepared->runtime->module->info;
		auto&       descriptors = *prepared;
		if (descriptors.gds.buffer != nullptr) {
			buffer.EndRendering();
			const auto barrier       = MakeGdsDependency(descriptors.gds.buffer);
			const auto shader_stages = ShaderPipelineStages(NativeShaderStage(program.stage));
			vk_buffer.pipelineBarrier(
			    vk::PipelineStageFlagBits::eHost | vk::PipelineStageFlagBits::eTransfer |
			        vk::PipelineStageFlagBits::eAllGraphics |
			        vk::PipelineStageFlagBits::eComputeShader,
			    shader_stages, vk::DependencyFlags {}, 0, nullptr, 1, &barrier, 0, nullptr);
		}

		std::optional<::Common::HostProfile::Scope> transit;
		static auto* const transit_slot = ::Common::HostProfile::Register("commit.transit");
		transit.emplace(transit_slot);
		for (uint32_t i = 0; i < program.info.images.size(); i++) {
			auto& binding = descriptors.images[i];
			if (!binding.image_id) continue;
			auto& image = m_context.GetTextureCache().GetImage(binding.image_id);
			const auto&                 view = binding.desc.view_info;
			const ImageSubresourceRange range {view.base_level, view.level_count, view.base_layer,
			                                   view.layer_count};
			const bool storage = binding.desc.type == TextureCache::BindingType::Storage;
			if (image.binding.is_target) {
				const auto layout = image.binding.attachment_layout;
				EXIT_IF(layout == vk::ImageLayout::eUndefined);
				if (image.info.IsDepth()) {
					const auto host_view =
					    std::ranges::find(image.views, binding.image_view, &CachedImageView::view);
					EXIT_IF(storage || host_view == image.views.end());
					const auto aspect = host_view->info.aspect;
					if (aspect & ~DepthReadableAspects(layout)) {
						EXIT("sampling a writable depth/stencil attachment aspect\n");
					}
				}
				image.Transit(layout,
				              image.binding.attachment_access | vk::AccessFlagBits2::eShaderRead |
				                  (image.binding.shader_write ? vk::AccessFlagBits2::eShaderWrite
				                                              : vk::AccessFlags2 {}),
				              {}, vk_buffer);
			} else if (image.binding.force_general && !image.info.IsDepth()) {
				const vk::AccessFlags2 storage_access = image.binding.shader_write
				                                            ? vk::AccessFlagBits2::eShaderWrite
				                                            : vk::AccessFlags2 {};
				image.Transit(vk::ImageLayout::eGeneral,
				              vk::AccessFlagBits2::eShaderRead | storage_access, {}, vk_buffer);
			} else if (storage) {
				image.Transit(vk::ImageLayout::eGeneral,
				              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
				              range, vk_buffer);
			} else {
				image.Transit(image.ReadLayout(), vk::AccessFlagBits2::eShaderRead, range, vk_buffer);
			}
			binding.layout = image.backing.state.layout;
		}
		transit.reset();

		std::array<size_t, ShaderRecompiler::IR::ImageBindingCount> image_starts {};
		for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
			const auto index = std::countr_zero(mask);
			const auto kind = static_cast<BindingKind>(index);
			vk::WriteDescriptorSet write {};
			write.dstBinding = ShaderRecompiler::IR::NativeBinding(program.stage, kind);
			write.descriptorType = NativeDescriptorType(kind);
			write.descriptorCount = program.bindings.descriptor_counts[index];
			const auto image_start = image_cursor;
			if (ShaderRecompiler::IR::ImageBindingResourceClass(kind) !=
			    ShaderRecompiler::IR::ImageResourceClass::None) {
				image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] = image_start;
				image_cursor += write.descriptorCount;
			} else {
				switch (kind) {
					case BindingKind::Buffers:
						write.pBufferInfo = descriptors.buffers.data();
						break;
					case BindingKind::BdaPagetable:
					case BindingKind::FaultBuffer: {
						auto& cache = m_context.GetBufferCache();
						const auto* bda_buffer = kind == BindingKind::BdaPagetable
						                             ? cache.GetBdaPageTableBuffer()
						                             : cache.GetFaultBuffer();
						auto& view = address_buffers[kind == BindingKind::FaultBuffer];
						view = {bda_buffer->Handle(), 0, bda_buffer->Size()};
						write.pBufferInfo = &view;
						break;
					}
					case BindingKind::FlattenedSrt:
					case BindingKind::ShaderData:
					case BindingKind::SharedMemory:
					case BindingKind::Gds: {
						const vk::DescriptorBufferInfo* view = &descriptors.gds;
						if (kind == BindingKind::FlattenedSrt) {
							view = &descriptors.flattened_srt;
						} else if (kind == BindingKind::ShaderData) {
							view = &descriptors.shader_data_buffer;
						} else if (kind == BindingKind::SharedMemory) {
							view = &descriptors.shared_memory;
						}
						EXIT_IF(view->buffer == nullptr);
						write.pBufferInfo = view;
						break;
					}
					case BindingKind::Samplers:
						for (const auto sampler: descriptors.samplers) {
							m_descriptor_images[image_cursor++] = {sampler, nullptr, vk::ImageLayout::eUndefined};
						}
						break;
					case BindingKind::Count: EXIT("invalid descriptor binding kind");
				}
			}
			if (image_cursor != image_start) {
				write.pImageInfo = m_descriptor_images.data() + image_start;
			}
			m_descriptor_writes.push_back(write);
		}
		for (uint32_t i = 0; i < program.info.images.size(); ++i) {
			const auto& resource = program.info.images[i];
			const auto& texture = descriptors.images[i];
			if (resource.heap) continue;
			const auto kind = *ShaderRecompiler::IR::DescriptorBindingForImage(resource);
			const auto start = image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] +
			                   resource.descriptor_index;
			for (uint32_t mip = 0; mip < resource.mip_count; ++mip) {
				m_descriptor_images[start + mip] = MakeImageInfo(texture, mip);
			}
		}

		if (program.bindings.UsesPushData()) {
			std::ranges::copy(prepared->shader_data,
			                  push_data.dwords.begin() + program.bindings.push_data_start_dword);
			has_push_data = true;
		}
	}

	if (has_push_data) {
		vk_buffer.pushConstants(pipeline.pipeline_layout, pipeline.push_stages, 0,
		                        sizeof(push_data), push_data.dwords.data());
	}

	if (pipeline.joined && !m_descriptor_writes.empty()) {
		KYTY_HOST_SCOPE("commit.push");
		// Each stage has a set of its own, and its writes follow each other.
		size_t first = 0;
		for (const auto* prepared: prepared_bindings) {
			const auto& program = prepared->runtime->module->info;
			const auto  count =
			    static_cast<size_t>(std::popcount(program.bindings.descriptor_mask));
			if (count == 0) continue;
			const auto index = program.stage == ShaderType::Pixel ? PartPixelSet : PartVertexSet;
			const auto set   = m_context.GetDescriptorHeap().Commit(pipeline.part_sets[index]);
			const auto writes = std::span(m_descriptor_writes).subspan(first, count);
			for (auto& write: writes) {
				write.dstSet = set;
			}
			m_table_check.Set(m_context.GetCommandScheduler(), set, pipeline.part_sets[index],
			                  pipeline_bind_point, writes);
			m_context.GetGraphics().device.updateDescriptorSets(static_cast<uint32_t>(writes.size()),
			                                                    writes.data(), 0, nullptr);
			vk_buffer.bindDescriptorSets(pipeline_bind_point, pipeline.pipeline_layout, index, 1,
			                             &set, 0, nullptr);
			first += count;
		}
	} else if (!m_descriptor_writes.empty()) {
		KYTY_HOST_SCOPE("commit.push");
		if (pipeline.uses_push_descriptors) {
			m_table_check.Pushed(pipeline.descriptor_set_layout, m_descriptor_writes);
			vk_buffer.pushDescriptorSetKHR(pipeline_bind_point, pipeline.pipeline_layout, 0,
			                               static_cast<uint32_t>(m_descriptor_writes.size()),
			                               m_descriptor_writes.data());
		} else {
			const auto set = m_context.GetDescriptorHeap().Commit(pipeline.descriptor_set_layout);
			for (auto& write: m_descriptor_writes) {
				write.dstSet = set;
			}
			m_table_check.Set(m_context.GetCommandScheduler(), set, pipeline.descriptor_set_layout,
			                  pipeline_bind_point, m_descriptor_writes);
			m_context.GetGraphics().device.updateDescriptorSets(
			    static_cast<uint32_t>(m_descriptor_writes.size()), m_descriptor_writes.data(), 0,
			    nullptr);
			vk_buffer.bindDescriptorSets(pipeline_bind_point, pipeline.pipeline_layout, 0, 1, &set,
			                             0, nullptr);
		}
	} else if (!pipeline.joined) {
		m_table_check.None(pipeline.descriptor_set_layout);
	}
	m_table_check.Bound(m_context.GetCommandScheduler(), vk_buffer.Target(), pipeline.pipeline);
}

} // namespace Libs::Graphics
