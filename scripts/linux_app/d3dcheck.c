#define COBJMACROS
#include <windows.h>
#include <d3d11.h>
#include <stdio.h>
#include <stdint.h>

#define CHECK(operation) do { HRESULT result = (operation); if (FAILED(result)) { printf("FAIL %s: %#lx\n", #operation, result); return 1; } } while(0)
int main(void) {
    ID3D11Device *device = NULL;
    ID3D11DeviceContext *ctx = NULL;
    D3D_FEATURE_LEVEL level = 0;
    CHECK(D3D11CreateDevice(NULL, D3D_DRIVER_TYPE_HARDWARE, NULL, 0, NULL, 0, D3D11_SDK_VERSION,
                            &device, &level, &ctx));
    printf("D3D11 feature level %#x\n", (unsigned)level);
    D3D11_TEXTURE2D_DESC tex = {
       .Width = 320, .Height = 240, .MipLevels = 1, .ArraySize = 1,
       .Format = DXGI_FORMAT_R8G8B8A8_UNORM, .SampleDesc = { 1, 0 },
       .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_RENDER_TARGET
    };
    ID3D11Texture2D *color, *staging;
    ID3D11RenderTargetView *view;
    CHECK(ID3D11Device_CreateTexture2D(device, &tex, NULL, &color));
    CHECK(ID3D11Device_CreateRenderTargetView(device, (ID3D11Resource*)color, NULL, &view));
    tex.Usage = D3D11_USAGE_STAGING;
    tex.BindFlags = 0;
    tex.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    CHECK(ID3D11Device_CreateTexture2D(device, &tex, NULL, &staging));
    for(unsigned int pass = 0; pass < 2; pass++) {
        const float rgba[] = { (float)pass, (float)(1-pass), 0.f, 1.f };
        ID3D11DeviceContext_ClearRenderTargetView(ctx, view, rgba);
        ID3D11DeviceContext_CopyResource(ctx, (ID3D11Resource*)staging, (ID3D11Resource*)color);
        D3D11_MAPPED_SUBRESOURCE mapping;
        CHECK(ID3D11DeviceContext_Map(ctx, (ID3D11Resource*)staging, 0, D3D11_MAP_READ, 0, &mapping));
        for (UINT y = 0; y < tex.Height; ++y) {
            uint32_t *line = (uint32_t*)((BYTE*)mapping.pData + y*mapping.RowPitch);
            for (UINT x=0; x < tex.Width; ++x)
                if (line[x] != (pass ? 0xff0000ffu : 0xff00ff00u)) return 2;
        }
        ID3D11DeviceContext_Unmap(ctx, (ID3D11Resource*)staging, 0);
    }
    ID3D11Texture2D_Release(staging);
    ID3D11RenderTargetView_Release(view);
    ID3D11Texture2D_Release(color);
    ID3D11DeviceContext_Release(ctx);
    ID3D11Device_Release(device);
    puts("PASS D3D11 clear and readback of 2 x 320 x 240 pixels");
    return 0;
}
