// Draw a 2x2 texture over a window. The display observer checks the presented pixels.
#define COBJMACROS
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <stdio.h>

#define CHECK(call)                                                                                     \
    do {                                                                                                \
        HRESULT hr = (call);                                                                            \
        if (FAILED(hr)) {                                                                               \
            printf("%s failed: %#lx\n", #call, hr);                                                     \
            return 1;                                                                                   \
        }                                                                                               \
    } while (0)

static const char shader[] = "Texture2D tex : register(t0);"
                             "float4 vs(uint i : SV_VertexID) : SV_Position {"
                             "  return float4((i & 1) * 2.0 - 1.0, 1.0 - (i >> 1) * 2.0, 0, 1); }"
                             "float4 ps(float4 p : SV_Position) : SV_Target {"
                             "  return tex.Load(int3(p.x / 160.0, p.y / 120.0, 0)); }";

int main(void) {
    HWND window = CreateWindowA("STATIC", "Venus quad", WS_POPUP | WS_VISIBLE, 0, 0, 320, 240, NULL,
                                NULL, GetModuleHandle(NULL), NULL);
    if (!window)
        return 1;
    DXGI_SWAP_CHAIN_DESC swap = {
        .BufferDesc = {.Width = 320, .Height = 240, .Format = DXGI_FORMAT_R8G8B8A8_UNORM},
        .SampleDesc.Count = 1,
        .BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT,
        .BufferCount = 2,
        .OutputWindow = window,
        .Windowed = TRUE};
    ID3D11Device *dev;
    ID3D11DeviceContext *ctx;
    IDXGISwapChain *chain;
    CHECK(D3D11CreateDeviceAndSwapChain(NULL, D3D_DRIVER_TYPE_HARDWARE, NULL, 0, NULL, 0,
                                        D3D11_SDK_VERSION, &swap, &chain, &dev, NULL, &ctx));
    ID3D11Texture2D *buffer;
    ID3D11RenderTargetView *target;
    CHECK(IDXGISwapChain_GetBuffer(chain, 0, &IID_ID3D11Texture2D, (void **)&buffer));
    CHECK(ID3D11Device_CreateRenderTargetView(dev, (ID3D11Resource *)buffer, NULL, &target));

    const unsigned colors[] = {0xff0000ff, 0xff00ff00, 0xffff0000, 0xffffff00};
    D3D11_TEXTURE2D_DESC tex = {.Width = 2,
                                .Height = 2,
                                .MipLevels = 1,
                                .ArraySize = 1,
                                .Format = DXGI_FORMAT_R8G8B8A8_UNORM,
                                .SampleDesc.Count = 1,
                                .Usage = D3D11_USAGE_DEFAULT,
                                .BindFlags = D3D11_BIND_SHADER_RESOURCE};
    D3D11_SUBRESOURCE_DATA data = {.pSysMem = colors, .SysMemPitch = 8};
    ID3D11Texture2D *texture;
    ID3D11ShaderResourceView *view;
    CHECK(ID3D11Device_CreateTexture2D(dev, &tex, &data, &texture));
    CHECK(ID3D11Device_CreateShaderResourceView(dev, (ID3D11Resource *)texture, NULL, &view));
    ID3DBlob *vs, *ps;
    CHECK(D3DCompile(shader, sizeof(shader) - 1, NULL, NULL, NULL, "vs", "vs_5_0", 0, 0, &vs, NULL));
    CHECK(D3DCompile(shader, sizeof(shader) - 1, NULL, NULL, NULL, "ps", "ps_5_0", 0, 0, &ps, NULL));
    ID3D11VertexShader *vertex;
    ID3D11PixelShader *pixel;
    CHECK(ID3D11Device_CreateVertexShader(dev, ID3D10Blob_GetBufferPointer(vs),
                                          ID3D10Blob_GetBufferSize(vs), NULL, &vertex));
    CHECK(ID3D11Device_CreatePixelShader(dev, ID3D10Blob_GetBufferPointer(ps),
                                         ID3D10Blob_GetBufferSize(ps), NULL, &pixel));
    D3D11_VIEWPORT viewport = {0, 0, 320, 240, 0, 1};
    ID3D11DeviceContext_RSSetViewports(ctx, 1, &viewport);
    ID3D11DeviceContext_OMSetRenderTargets(ctx, 1, &target, NULL);
    ID3D11DeviceContext_VSSetShader(ctx, vertex, NULL, 0);
    ID3D11DeviceContext_PSSetShader(ctx, pixel, NULL, 0);
    ID3D11DeviceContext_PSSetShaderResources(ctx, 0, 1, &view);
    ID3D11DeviceContext_IASetPrimitiveTopology(ctx, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    for (int frame = 0; frame < 5; frame++) {
        ID3D11DeviceContext_Draw(ctx, 4, 0);
        CHECK(IDXGISwapChain_Present(chain, 1, 0));
    }
    puts("PASS_DXGI_PRESENT");
    fflush(stdout);
    char test[32] = {0};
    if (GetEnvironmentVariableA("TEST_APP", test, sizeof(test)) &&
        !lstrcmpA(test, "shared-wine")) {
        // Keep the swapchain alive until the guest observer has checked
        // both clients. A failed observer cannot keep the test open forever.
        for (int i = 0; i < 1200; ++i) {
            MSG msg;
            while (PeekMessageA(&msg, NULL, WM_KEYFIRST, WM_KEYLAST, PM_REMOVE)) {
                if (msg.message == WM_KEYDOWN && msg.wParam == '7') {
                    // Flip the texture coordinates horizontally after Chrome exits.
                    const unsigned flipped[] = {colors[1], colors[0], colors[3], colors[2]};
                    ID3D11DeviceContext_UpdateSubresource(ctx, (ID3D11Resource *)texture,
                                                         0, NULL, flipped, 8, 0);
                    ID3D11DeviceContext_Draw(ctx, 4, 0);
                    CHECK(IDXGISwapChain_Present(chain, 1, 0));
                }
            }
            if (GetFileAttributesA("C:\\finish-quad") != INVALID_FILE_ATTRIBUTES)
                return 0;
            Sleep(50);
        }
        return 1;
    }
    Sleep(2000);
    return 0;
}
