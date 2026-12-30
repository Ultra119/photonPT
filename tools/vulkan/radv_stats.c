/* Compile: gcc -O2 tools/vulkan/radv_stats.c -o tools/vulkan/radv_stats -lvulkan */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

static void die(const char *msg, VkResult r) {
    fprintf(stderr, "FATAL %s: %d\n", msg, (int)r);
    exit(1);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <comp.spv ...> | --gfx <vert.spv> <frag.spv>\n", argv[0]);
        return 1;
    }

    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance inst = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&ici, NULL, &inst);
    if (r != VK_SUCCESS) die("vkCreateInstance", r);

    uint32_t gpuCount = 0;
    vkEnumeratePhysicalDevices(inst, &gpuCount, NULL);
    VkPhysicalDevice gpus[8];
    if (gpuCount > 8) gpuCount = 8;
    vkEnumeratePhysicalDevices(inst, &gpuCount, gpus);
    VkPhysicalDevice gpu = gpus[0];
    for (uint32_t i = 0; i < gpuCount; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(gpus[i], &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            gpu = gpus[i];
            fprintf(stderr, "GPU: %s\n", p.deviceName);
            break;
        }
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };

    const char *exts[] = { VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME };
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pepf = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
        .pipelineExecutableInfo = VK_TRUE,
    };
    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &pepf,
        .descriptorIndexing = VK_TRUE,
        .descriptorBindingPartiallyBound = VK_TRUE,
        .descriptorBindingUpdateUnusedWhilePending = VK_TRUE,
        .descriptorBindingSampledImageUpdateAfterBind = VK_TRUE,
        .descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE,
        .descriptorBindingStorageImageUpdateAfterBind = VK_TRUE,
        .descriptorBindingUniformBufferUpdateAfterBind = VK_TRUE,
        .runtimeDescriptorArray = VK_TRUE,
        .shaderFloat16 = VK_TRUE,
        .shaderInt8 = VK_TRUE,
        .storageBuffer8BitAccess = VK_TRUE,
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &f12,
        .features = {
            .shaderStorageImageReadWithoutFormat = VK_TRUE,
            .shaderStorageImageWriteWithoutFormat = VK_TRUE,
            .shaderInt16 = VK_TRUE,
            .vertexPipelineStoresAndAtomics = VK_TRUE,
            .fragmentStoresAndAtomics = VK_TRUE,
        },
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &f2,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 1,
        .ppEnabledExtensionNames = exts,
    };
    VkDevice dev = VK_NULL_HANDLE;
    r = vkCreateDevice(gpu, &dci, NULL, &dev);
    if (r != VK_SUCCESS) die("vkCreateDevice", r);

    PFN_vkGetPipelineExecutablePropertiesKHR pGetProps =
        (PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr(dev, "vkGetPipelineExecutablePropertiesKHR");
    PFN_vkGetPipelineExecutableStatisticsKHR pGetStats =
        (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(dev, "vkGetPipelineExecutableStatisticsKHR");

    // Set 0 matching Iris 26.4 VulkanSamplerHeap layout
    enum { NUM_BINDINGS = 4 + 128 };
    VkDescriptorSetLayoutBinding bindings[NUM_BINDINGS];
    VkDescriptorBindingFlags bflags[NUM_BINDINGS];
    memset(bindings, 0, sizeof(bindings));
    memset(bflags, 0, sizeof(bflags));
    VkDescriptorBindingFlags uab = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;

    bindings[0] = (VkDescriptorSetLayoutBinding){ 0, VK_DESCRIPTOR_TYPE_SAMPLER, 128, VK_SHADER_STAGE_ALL, NULL };
    bindings[1] = (VkDescriptorSetLayoutBinding){ 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2048, VK_SHADER_STAGE_ALL, NULL };
    bindings[2] = (VkDescriptorSetLayoutBinding){ 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256, VK_SHADER_STAGE_ALL, NULL };
    bindings[3] = (VkDescriptorSetLayoutBinding){ 3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 15, VK_SHADER_STAGE_ALL, NULL };
    for (int i = 0; i < 4; i++) bflags[i] = uab;
    for (int i = 0; i < 128; i++) {
        bindings[4 + i] = (VkDescriptorSetLayoutBinding){ 4 + i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_ALL, NULL };
        bflags[4 + i] = uab;
    }

    VkDescriptorSetLayoutBindingFlagsCreateInfo bfci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
        .bindingCount = NUM_BINDINGS,
        .pBindingFlags = bflags,
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = &bfci,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
        .bindingCount = NUM_BINDINGS,
        .pBindings = bindings,
    };
    VkDescriptorSetLayout set0 = VK_NULL_HANDLE;
    r = vkCreateDescriptorSetLayout(dev, &dslci, NULL, &set0);
    if (r != VK_SUCCESS) die("vkCreateDescriptorSetLayout(set0)", r);

    // Set 1 matching Iris/Sodium per-draw descriptors (binding 0 sampled images, binding 40 UBO)
    VkDescriptorSetLayoutBinding s1_bindings[4] = {
        { 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 64, VK_SHADER_STAGE_ALL, NULL },
        { 1, VK_DESCRIPTOR_TYPE_SAMPLER, 64, VK_SHADER_STAGE_ALL, NULL },
        { 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64, VK_SHADER_STAGE_ALL, NULL },
        { 40, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL },
    };
    VkDescriptorBindingFlags s1_flags[4] = { uab, uab, uab, uab };
    VkDescriptorSetLayoutBindingFlagsCreateInfo s1_bfci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
        .bindingCount = 4,
        .pBindingFlags = s1_flags,
    };
    VkDescriptorSetLayoutCreateInfo s1_dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = &s1_bfci,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
        .bindingCount = 4,
        .pBindings = s1_bindings,
    };
    VkDescriptorSetLayout set1 = VK_NULL_HANDLE;
    r = vkCreateDescriptorSetLayout(dev, &s1_dslci, NULL, &set1);
    if (r != VK_SUCCESS) die("vkCreateDescriptorSetLayout(set1)", r);

    VkDescriptorSetLayout sets[2] = { set0, set1 };
    VkPushConstantRange pcr = { VK_SHADER_STAGE_ALL, 0, 256 };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 2,
        .pSetLayouts = sets,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VkPipelineLayout layout = VK_NULL_HANDLE;
    r = vkCreatePipelineLayout(dev, &plci, NULL, &layout);
    if (r != VK_SUCCESS) die("vkCreatePipelineLayout", r);

    if (argc >= 4 && strcmp(argv[1], "--gfx") == 0) {
        const char *vpath = argv[2];
        const char *fpath = argv[3];
        VkShaderModule mods[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
        const char *paths[2] = { vpath, fpath };
        for (int m = 0; m < 2; m++) {
            FILE *f = fopen(paths[m], "rb");
            if (!f) { perror(paths[m]); return 1; }
            fseek(f, 0, SEEK_END);
            long sz = ftell(f);
            fseek(f, 0, SEEK_SET);
            uint32_t *code = malloc(sz);
            if (fread(code, 1, sz, f) != (size_t)sz) { fclose(f); free(code); return 1; }
            fclose(f);
            VkShaderModuleCreateInfo smci = {
                .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                .codeSize = (size_t)sz,
                .pCode = code,
            };
            r = vkCreateShaderModule(dev, &smci, NULL, &mods[m]);
            free(code);
            if (r != VK_SUCCESS) die("vkCreateShaderModule(gfx)", r);
        }

        VkAttachmentDescription atts[8];
        VkAttachmentReference refs[8];
        VkPipelineColorBlendAttachmentState blends[8];
        for (int i = 0; i < 8; i++) {
            atts[i] = (VkAttachmentDescription){
                .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            };
            refs[i] = (VkAttachmentReference){ i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
            blends[i] = (VkPipelineColorBlendAttachmentState){
                .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
            };
        }
        VkSubpassDescription subpass = {
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .colorAttachmentCount = 8,
            .pColorAttachments = refs,
        };
        VkRenderPassCreateInfo rpci = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = 8,
            .pAttachments = atts,
            .subpassCount = 1,
            .pSubpasses = &subpass,
        };
        VkRenderPass rp = VK_NULL_HANDLE;
        r = vkCreateRenderPass(dev, &rpci, NULL, &rp);
        if (r != VK_SUCCESS) die("vkCreateRenderPass", r);

        VkPipelineShaderStageCreateInfo stages[2] = {
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = mods[0], .pName = "main" },
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = mods[1], .pName = "main" },
        };
        VkVertexInputBindingDescription vbind = { 0, 256, VK_VERTEX_INPUT_RATE_VERTEX };
        VkVertexInputAttributeDescription vattrs[16];
        for (uint32_t i = 0; i < 16; i++) {
            vattrs[i] = (VkVertexInputAttributeDescription){ i, 0, VK_FORMAT_R32G32B32A32_SFLOAT, i * 16 };
        }
        VkPipelineVertexInputStateCreateInfo vi = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            .vertexBindingDescriptionCount = 1,
            .pVertexBindingDescriptions = &vbind,
            .vertexAttributeDescriptionCount = 16,
            .pVertexAttributeDescriptions = vattrs,
        };
        VkPipelineInputAssemblyStateCreateInfo ia = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
        VkViewport vp = { 0, 0, 1920, 1080, 0, 1 };
        VkRect2D sc = { {0, 0}, {1920, 1080} };
        VkPipelineViewportStateCreateInfo vps = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc };
        VkPipelineRasterizationStateCreateInfo rs = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .lineWidth = 1.0f };
        VkPipelineMultisampleStateCreateInfo ms = { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
        VkPipelineColorBlendStateCreateInfo cb = { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 8, .pAttachments = blends };

        VkGraphicsPipelineCreateInfo gpci = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR,
            .stageCount = 2,
            .pStages = stages,
            .pVertexInputState = &vi,
            .pInputAssemblyState = &ia,
            .pViewportState = &vps,
            .pRasterizationState = &rs,
            .pMultisampleState = &ms,
            .pColorBlendState = &cb,
            .layout = layout,
            .renderPass = rp,
            .subpass = 0,
        };
        VkPipeline pipe = VK_NULL_HANDLE;
        r = vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "gfx pipe fail %s: %d\n", fpath, r);
        } else {
            VkPipelineInfoKHR pinfo = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = pipe };
            uint32_t execCount = 0;
            pGetProps(dev, &pinfo, &execCount, NULL);
            VkPipelineExecutablePropertiesKHR props[8];
            for (uint32_t i = 0; i < execCount && i < 8; i++) props[i] = (VkPipelineExecutablePropertiesKHR){ .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR };
            pGetProps(dev, &pinfo, &execCount, props);
            printf("=== %s ===\n", fpath);
            for (uint32_t i = 0; i < execCount && i < 8; i++) {
                printf("  exec[%u]: %s (stages=0x%x subgroupSize=%u)\n", i, props[i].name, props[i].stages, props[i].subgroupSize);
                VkPipelineExecutableInfoKHR einfo = { .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, .pipeline = pipe, .executableIndex = i };
                uint32_t statCount = 0;
                pGetStats(dev, &einfo, &statCount, NULL);
                VkPipelineExecutableStatisticKHR stats[32];
                for (uint32_t s = 0; s < statCount && s < 32; s++) stats[s] = (VkPipelineExecutableStatisticKHR){ .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR };
                pGetStats(dev, &einfo, &statCount, stats);
                for (uint32_t s = 0; s < statCount && s < 32; s++) {
                    printf("    %-24s: ", stats[s].name);
                    if (stats[s].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) printf("%lld\n", (long long)stats[s].value.i64);
                    else if (stats[s].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) printf("%llu\n", (unsigned long long)stats[s].value.u64);
                    else if (stats[s].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR) printf("%.3f\n", stats[s].value.f64);
                    else printf("%s\n", stats[s].value.b32 ? "true" : "false");
                }
            }
            vkDestroyPipeline(dev, pipe, NULL);
        }
        vkDestroyRenderPass(dev, rp, NULL);
        vkDestroyShaderModule(dev, mods[0], NULL);
        vkDestroyShaderModule(dev, mods[1], NULL);
        vkDestroyPipelineLayout(dev, layout, NULL);
        vkDestroyDescriptorSetLayout(dev, set0, NULL);
        vkDestroyDevice(dev, NULL);
        vkDestroyInstance(inst, NULL);
        return 0;
    }

    for (int a = 1; a < argc; a++) {
        const char *path = argv[a];
        FILE *f = fopen(path, "rb");
        if (!f) { perror(path); continue; }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        uint32_t *code = malloc(sz);
        if (fread(code, 1, sz, f) != (size_t)sz) {
            fclose(f);
            free(code);
            continue;
        }
        fclose(f);

        VkShaderModuleCreateInfo smci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = (size_t)sz,
            .pCode = code,
        };
        VkShaderModule mod = VK_NULL_HANDLE;
        r = vkCreateShaderModule(dev, &smci, NULL, &mod);
        free(code);
        if (r != VK_SUCCESS) { fprintf(stderr, "module fail %s: %d\n", path, r); continue; }

        VkComputePipelineCreateInfo cpci = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR,
            .stage = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = mod,
                .pName = "main",
            },
            .layout = layout,
        };
        VkPipeline pipe = VK_NULL_HANDLE;
        r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "pipe fail %s: %d\n", path, r);
            vkDestroyShaderModule(dev, mod, NULL);
            continue;
        }

        VkPipelineInfoKHR pinfo = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = pipe };
        uint32_t execCount = 0;
        pGetProps(dev, &pinfo, &execCount, NULL);
        VkPipelineExecutablePropertiesKHR props[8];
        for (uint32_t i = 0; i < execCount && i < 8; i++) props[i] = (VkPipelineExecutablePropertiesKHR){ .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR };
        pGetProps(dev, &pinfo, &execCount, props);

        printf("=== %s ===\n", path);
        for (uint32_t i = 0; i < execCount && i < 8; i++) {
            printf("  exec[%u]: %s (subgroupSize=%u)\n", i, props[i].name, props[i].subgroupSize);
            VkPipelineExecutableInfoKHR einfo = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
                .pipeline = pipe,
                .executableIndex = i,
            };
            uint32_t statCount = 0;
            pGetStats(dev, &einfo, &statCount, NULL);
            VkPipelineExecutableStatisticKHR stats[32];
            for (uint32_t s = 0; s < statCount && s < 32; s++) stats[s] = (VkPipelineExecutableStatisticKHR){ .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR };
            pGetStats(dev, &einfo, &statCount, stats);
            for (uint32_t s = 0; s < statCount && s < 32; s++) {
                printf("    %-24s: ", stats[s].name);
                if (stats[s].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) printf("%lld\n", (long long)stats[s].value.i64);
                else if (stats[s].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) printf("%llu\n", (unsigned long long)stats[s].value.u64);
                else if (stats[s].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR) printf("%.3f\n", stats[s].value.f64);
                else printf("%s\n", stats[s].value.b32 ? "true" : "false");
            }
        }

        vkDestroyPipeline(dev, pipe, NULL);
        vkDestroyShaderModule(dev, mod, NULL);
    }

    vkDestroyPipelineLayout(dev, layout, NULL);
    vkDestroyDescriptorSetLayout(dev, set0, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return 0;
}
