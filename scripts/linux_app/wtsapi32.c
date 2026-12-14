/*
 * Clean-room Win32 WTSAPI32 shim for local console sessions under Wine.
 *
 * SteamVR's vrcompositor.exe queries WTSQuerySessionInformationA for
 * WTSSessionInfoEx (25) and WTSIsRemoteSession (29). Stock Wine returns FALSE
 * for both classes, causing vrcompositor to assume the Windows console is
 * locked, invalidate every head pose, and fade the headset display to black.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wtsapi32.h>
#include <stdint.h>
#include <string.h>

#define CRAN_WTS_SESSION_INFO_CLASS_ID 4
#define CRAN_WTS_USER_NAME 5
#define CRAN_WTS_WINSTATION_NAME 6
#define CRAN_WTS_DOMAIN_NAME 7
#define CRAN_WTS_CONNECT_STATE 8
#define CRAN_WTS_CLIENT_NAME 10
#define CRAN_WTS_CLIENT_PROTOCOL_TYPE 16
#define CRAN_WTS_SESSION_INFO 24
#define CRAN_WTS_SESSION_INFO_EX 25
#define CRAN_WTS_IS_REMOTE_SESSION 29

#define CRAN_WTS_SESSIONSTATE_UNLOCK 1
#define CRAN_SERVER_HANDLE ((HANDLE)(uintptr_t)0x57545331u)

typedef struct {
    ULONG SessionId;
    WTS_CONNECTSTATE_CLASS SessionState;
    LONG SessionFlags;
    CHAR WinStationName[33];
    CHAR UserName[21];
    CHAR DomainName[18];
    LARGE_INTEGER LogonTime;
    LARGE_INTEGER ConnectTime;
    LARGE_INTEGER DisconnectTime;
    LARGE_INTEGER LastInputTime;
    LARGE_INTEGER CurrentTime;
    DWORD IncomingBytes;
    DWORD OutgoingBytes;
    DWORD IncomingFrames;
    DWORD OutgoingFrames;
    DWORD IncomingCompressedBytes;
    DWORD OutgoingCompressedBytes;
} CRAN_WTSINFOEX_LEVEL1_A;

typedef struct {
    DWORD Level;
    CRAN_WTSINFOEX_LEVEL1_A Level1;
} CRAN_WTSINFOEX_A;

typedef struct {
    ULONG SessionId;
    WTS_CONNECTSTATE_CLASS SessionState;
    LONG SessionFlags;
    WCHAR WinStationName[33];
    WCHAR UserName[21];
    WCHAR DomainName[18];
    LARGE_INTEGER LogonTime;
    LARGE_INTEGER ConnectTime;
    LARGE_INTEGER DisconnectTime;
    LARGE_INTEGER LastInputTime;
    LARGE_INTEGER CurrentTime;
    DWORD IncomingBytes;
    DWORD OutgoingBytes;
    DWORD IncomingFrames;
    DWORD OutgoingFrames;
    DWORD IncomingCompressedBytes;
    DWORD OutgoingCompressedBytes;
} CRAN_WTSINFOEX_LEVEL1_W;

typedef struct {
    DWORD Level;
    CRAN_WTSINFOEX_LEVEL1_W Level1;
} CRAN_WTSINFOEX_W;

typedef struct {
    WTS_CONNECTSTATE_CLASS State;
    DWORD SessionId;
    DWORD IncomingBytes;
    DWORD OutgoingBytes;
    DWORD IncomingFrames;
    DWORD OutgoingFrames;
    DWORD IncomingCompressedBytes;
    DWORD OutgoingCompressedBytes;
    CHAR WinStationName[32];
    CHAR Domain[17];
    CHAR UserName[21];
    LARGE_INTEGER ConnectTime;
    LARGE_INTEGER DisconnectTime;
    LARGE_INTEGER LastInputTime;
    LARGE_INTEGER LogonTime;
    LARGE_INTEGER CurrentTime;
} CRAN_WTSINFO_A;

typedef struct {
    WTS_CONNECTSTATE_CLASS State;
    DWORD SessionId;
    DWORD IncomingBytes;
    DWORD OutgoingBytes;
    DWORD IncomingFrames;
    DWORD OutgoingFrames;
    DWORD IncomingCompressedBytes;
    DWORD OutgoingCompressedBytes;
    WCHAR WinStationName[32];
    WCHAR Domain[17];
    WCHAR UserName[21];
    LARGE_INTEGER ConnectTime;
    LARGE_INTEGER DisconnectTime;
    LARGE_INTEGER LastInputTime;
    LARGE_INTEGER LogonTime;
    LARGE_INTEGER CurrentTime;
} CRAN_WTSINFO_W;

static void *wts_zalloc(SIZE_T size) {
    return HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, size);
}

static DWORD current_session_id(DWORD requested) {
    if (requested != WTS_CURRENT_SESSION) {
        return requested;
    }
    DWORD sid = 0;
    if (!ProcessIdToSessionId(GetCurrentProcessId(), &sid)) {
        return 1;
    }
    return sid;
}

static LARGE_INTEGER now_filetime(void) {
    FILETIME ft;
    LARGE_INTEGER li;
    GetSystemTimeAsFileTime(&ft);
    li.LowPart = ft.dwLowDateTime;
    li.HighPart = (LONG)ft.dwHighDateTime;
    return li;
}

static void copy_user_a(CHAR *dst, DWORD cap) {
    DWORD n = cap;
    if (!GetUserNameA(dst, &n) && cap > 0) {
        dst[0] = '\0';
    }
}

static void copy_user_w(WCHAR *dst, DWORD cap) {
    DWORD n = cap;
    if (!GetUserNameW(dst, &n) && cap > 0) {
        dst[0] = L'\0';
    }
}

static void copy_domain_a(CHAR *dst, DWORD cap) {
    DWORD n = cap;
    if (!GetComputerNameA(dst, &n) && cap > 0) {
        dst[0] = '\0';
    }
}

static void copy_domain_w(WCHAR *dst, DWORD cap) {
    DWORD n = cap;
    if (!GetComputerNameW(dst, &n) && cap > 0) {
        dst[0] = L'\0';
    }
}

static BOOL alloc_str_a(const CHAR *src, LPSTR *out, DWORD *bytes) {
    SIZE_T len = strlen(src) + 1;
    CHAR *buf = (CHAR *)wts_zalloc(len);
    if (!buf) {
        SetLastError(ERROR_OUTOFMEMORY);
        return FALSE;
    }
    memcpy(buf, src, len);
    *out = buf;
    *bytes = (DWORD)len;
    return TRUE;
}

static BOOL alloc_str_w(const WCHAR *src, LPWSTR *out, DWORD *bytes) {
    SIZE_T chars = wcslen(src) + 1;
    SIZE_T len = chars * sizeof(WCHAR);
    WCHAR *buf = (WCHAR *)wts_zalloc(len);
    if (!buf) {
        SetLastError(ERROR_OUTOFMEMORY);
        return FALSE;
    }
    memcpy(buf, src, len);
    *out = buf;
    *bytes = (DWORD)len;
    return TRUE;
}

VOID WINAPI WTSFreeMemory(PVOID pMemory) {
    if (pMemory) {
        HeapFree(GetProcessHeap(), 0, pMemory);
    }
}

BOOL WINAPI WTSFreeMemoryExA(WTS_TYPE_CLASS WTSTypeClass, PVOID pMemory, ULONG NumberOfEntries) {
    (void)WTSTypeClass;
    (void)NumberOfEntries;
    WTSFreeMemory(pMemory);
    return TRUE;
}

BOOL WINAPI WTSFreeMemoryExW(WTS_TYPE_CLASS WTSTypeClass, PVOID pMemory, ULONG NumberOfEntries) {
    (void)WTSTypeClass;
    (void)NumberOfEntries;
    WTSFreeMemory(pMemory);
    return TRUE;
}

HANDLE WINAPI WTSOpenServerA(LPSTR pServerName) {
    (void)pServerName;
    return CRAN_SERVER_HANDLE;
}

HANDLE WINAPI WTSOpenServerW(LPWSTR pServerName) {
    (void)pServerName;
    return CRAN_SERVER_HANDLE;
}

HANDLE WINAPI WTSOpenServerExA(LPSTR pServerName) {
    (void)pServerName;
    return CRAN_SERVER_HANDLE;
}

HANDLE WINAPI WTSOpenServerExW(LPWSTR pServerName) {
    (void)pServerName;
    return CRAN_SERVER_HANDLE;
}

VOID WINAPI WTSCloseServer(HANDLE hServer) {
    (void)hServer;
}

BOOL WINAPI WTSRegisterSessionNotification(HWND hWnd, DWORD dwFlags) {
    (void)hWnd;
    (void)dwFlags;
    return TRUE;
}

BOOL WINAPI WTSRegisterSessionNotificationEx(HANDLE hServer, HWND hWnd, DWORD dwFlags) {
    (void)hServer;
    (void)hWnd;
    (void)dwFlags;
    return TRUE;
}

BOOL WINAPI WTSUnRegisterSessionNotification(HWND hWnd) {
    (void)hWnd;
    return TRUE;
}

BOOL WINAPI WTSUnRegisterSessionNotificationEx(HANDLE hServer, HWND hWnd) {
    (void)hServer;
    (void)hWnd;
    return TRUE;
}

BOOL WINAPI WTSQuerySessionInformationA(
    HANDLE hServer,
    DWORD SessionId,
    WTS_INFO_CLASS WTSInfoClass,
    LPSTR *ppBuffer,
    DWORD *pBytesReturned
) {
    (void)hServer;
    if (!ppBuffer || !pBytesReturned) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    *ppBuffer = NULL;
    *pBytesReturned = 0;

    switch ((int)WTSInfoClass) {
    case CRAN_WTS_SESSION_INFO_CLASS_ID: {
        DWORD *val = (DWORD *)wts_zalloc(sizeof(DWORD));
        if (!val) return FALSE;
        *val = current_session_id(SessionId);
        *ppBuffer = (LPSTR)val;
        *pBytesReturned = sizeof(DWORD);
        return TRUE;
    }
    case CRAN_WTS_CONNECT_STATE: {
        DWORD *val = (DWORD *)wts_zalloc(sizeof(DWORD));
        if (!val) return FALSE;
        *val = WTSActive;
        *ppBuffer = (LPSTR)val;
        *pBytesReturned = sizeof(DWORD);
        return TRUE;
    }
    case CRAN_WTS_CLIENT_PROTOCOL_TYPE: {
        USHORT *val = (USHORT *)wts_zalloc(sizeof(USHORT));
        if (!val) return FALSE;
        *val = 0; /* Local console */
        *ppBuffer = (LPSTR)val;
        *pBytesReturned = sizeof(USHORT);
        return TRUE;
    }
    case CRAN_WTS_IS_REMOTE_SESSION: {
        BOOLEAN *val = (BOOLEAN *)wts_zalloc(sizeof(BOOLEAN));
        if (!val) return FALSE;
        *val = FALSE;
        *ppBuffer = (LPSTR)val;
        *pBytesReturned = sizeof(BOOLEAN);
        return TRUE;
    }
    case CRAN_WTS_WINSTATION_NAME:
        return alloc_str_a("Console", ppBuffer, pBytesReturned);
    case CRAN_WTS_CLIENT_NAME:
        return alloc_str_a("", ppBuffer, pBytesReturned);
    case CRAN_WTS_USER_NAME: {
        CHAR buf[256] = {0};
        copy_user_a(buf, sizeof(buf));
        return alloc_str_a(buf, ppBuffer, pBytesReturned);
    }
    case CRAN_WTS_DOMAIN_NAME: {
        CHAR buf[256] = {0};
        copy_domain_a(buf, sizeof(buf));
        return alloc_str_a(buf, ppBuffer, pBytesReturned);
    }
    case CRAN_WTS_SESSION_INFO: {
        CRAN_WTSINFO_A *info = (CRAN_WTSINFO_A *)wts_zalloc(sizeof(*info));
        if (!info) return FALSE;
        info->State = WTSActive;
        info->SessionId = current_session_id(SessionId);
        memcpy(info->WinStationName, "Console", sizeof("Console"));
        copy_user_a(info->UserName, sizeof(info->UserName));
        copy_domain_a(info->Domain, sizeof(info->Domain));
        info->CurrentTime = now_filetime();
        *ppBuffer = (LPSTR)info;
        *pBytesReturned = sizeof(*info);
        return TRUE;
    }
    case CRAN_WTS_SESSION_INFO_EX: {
        CRAN_WTSINFOEX_A *info = (CRAN_WTSINFOEX_A *)wts_zalloc(sizeof(*info));
        if (!info) return FALSE;
        info->Level = 1;
        info->Level1.SessionId = current_session_id(SessionId);
        info->Level1.SessionState = WTSActive;
        info->Level1.SessionFlags = CRAN_WTS_SESSIONSTATE_UNLOCK;
        memcpy(info->Level1.WinStationName, "Console", sizeof("Console"));
        copy_user_a(info->Level1.UserName, sizeof(info->Level1.UserName));
        copy_domain_a(info->Level1.DomainName, sizeof(info->Level1.DomainName));
        info->Level1.CurrentTime = now_filetime();
        *ppBuffer = (LPSTR)info;
        *pBytesReturned = sizeof(*info);
        return TRUE;
    }
    default:
        SetLastError(ERROR_NOT_SUPPORTED);
        return FALSE;
    }
}

BOOL WINAPI WTSQuerySessionInformationW(
    HANDLE hServer,
    DWORD SessionId,
    WTS_INFO_CLASS WTSInfoClass,
    LPWSTR *ppBuffer,
    DWORD *pBytesReturned
) {
    (void)hServer;
    if (!ppBuffer || !pBytesReturned) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    *ppBuffer = NULL;
    *pBytesReturned = 0;

    switch ((int)WTSInfoClass) {
    case CRAN_WTS_SESSION_INFO_CLASS_ID:
    case CRAN_WTS_CONNECT_STATE:
    case CRAN_WTS_CLIENT_PROTOCOL_TYPE:
    case CRAN_WTS_IS_REMOTE_SESSION:
        return WTSQuerySessionInformationA(
            hServer, SessionId, WTSInfoClass, (LPSTR *)ppBuffer, pBytesReturned);
    case CRAN_WTS_WINSTATION_NAME:
        return alloc_str_w(L"Console", ppBuffer, pBytesReturned);
    case CRAN_WTS_CLIENT_NAME:
        return alloc_str_w(L"", ppBuffer, pBytesReturned);
    case CRAN_WTS_USER_NAME: {
        WCHAR buf[256] = {0};
        copy_user_w(buf, 256);
        return alloc_str_w(buf, ppBuffer, pBytesReturned);
    }
    case CRAN_WTS_DOMAIN_NAME: {
        WCHAR buf[256] = {0};
        copy_domain_w(buf, 256);
        return alloc_str_w(buf, ppBuffer, pBytesReturned);
    }
    case CRAN_WTS_SESSION_INFO: {
        CRAN_WTSINFO_W *info = (CRAN_WTSINFO_W *)wts_zalloc(sizeof(*info));
        if (!info) return FALSE;
        info->State = WTSActive;
        info->SessionId = current_session_id(SessionId);
        memcpy(info->WinStationName, L"Console", sizeof(L"Console"));
        copy_user_w(info->UserName, 21);
        copy_domain_w(info->Domain, 17);
        info->CurrentTime = now_filetime();
        *ppBuffer = (LPWSTR)info;
        *pBytesReturned = sizeof(*info);
        return TRUE;
    }
    case CRAN_WTS_SESSION_INFO_EX: {
        CRAN_WTSINFOEX_W *info = (CRAN_WTSINFOEX_W *)wts_zalloc(sizeof(*info));
        if (!info) return FALSE;
        info->Level = 1;
        info->Level1.SessionId = current_session_id(SessionId);
        info->Level1.SessionState = WTSActive;
        info->Level1.SessionFlags = CRAN_WTS_SESSIONSTATE_UNLOCK;
        memcpy(info->Level1.WinStationName, L"Console", sizeof(L"Console"));
        copy_user_w(info->Level1.UserName, 21);
        copy_domain_w(info->Level1.DomainName, 18);
        info->Level1.CurrentTime = now_filetime();
        *ppBuffer = (LPWSTR)info;
        *pBytesReturned = sizeof(*info);
        return TRUE;
    }
    default:
        SetLastError(ERROR_NOT_SUPPORTED);
        return FALSE;
    }
}

BOOL WINAPI WTSEnumerateSessionsA(
    HANDLE hServer, DWORD Reserved, DWORD Version,
    PWTS_SESSION_INFOA *ppSessionInfo, DWORD *pCount
) {
    (void)hServer;
    if (Reserved != 0 || Version != 1 || !ppSessionInfo || !pCount) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    SIZE_T str_size = sizeof("Console");
    BYTE *mem = (BYTE *)wts_zalloc(sizeof(WTS_SESSION_INFOA) + str_size);
    if (!mem) return FALSE;
    WTS_SESSION_INFOA *info = (WTS_SESSION_INFOA *)mem;
    CHAR *station = (CHAR *)(mem + sizeof(WTS_SESSION_INFOA));
    memcpy(station, "Console", str_size);
    info->SessionId = current_session_id(WTS_CURRENT_SESSION);
    info->pWinStationName = station;
    info->State = WTSActive;
    *ppSessionInfo = info;
    *pCount = 1;
    return TRUE;
}

BOOL WINAPI WTSEnumerateSessionsW(
    HANDLE hServer, DWORD Reserved, DWORD Version,
    PWTS_SESSION_INFOW *ppSessionInfo, DWORD *pCount
) {
    (void)hServer;
    if (Reserved != 0 || Version != 1 || !ppSessionInfo || !pCount) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    SIZE_T str_size = sizeof(L"Console");
    BYTE *mem = (BYTE *)wts_zalloc(sizeof(WTS_SESSION_INFOW) + str_size);
    if (!mem) return FALSE;
    WTS_SESSION_INFOW *info = (WTS_SESSION_INFOW *)mem;
    WCHAR *station = (WCHAR *)(mem + sizeof(WTS_SESSION_INFOW));
    memcpy(station, L"Console", str_size);
    info->SessionId = current_session_id(WTS_CURRENT_SESSION);
    info->pWinStationName = station;
    info->State = WTSActive;
    *ppSessionInfo = info;
    *pCount = 1;
    return TRUE;
}

BOOL WINAPI WTSQueryUserToken(ULONG SessionId, PHANDLE phToken) {
    (void)SessionId;
    if (!phToken) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    HANDLE proc_tok = NULL;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_DUPLICATE | TOKEN_QUERY, &proc_tok)) {
        return FALSE;
    }
    BOOL ok = DuplicateTokenEx(
        proc_tok, TOKEN_ALL_ACCESS, NULL, SecurityImpersonation, TokenPrimary, phToken);
    CloseHandle(proc_tok);
    return ok;
}

/* Remaining WTS exports: fail cleanly with ERROR_CALL_NOT_IMPLEMENTED. */
static BOOL not_impl_bool(void) {
    SetLastError(ERROR_CALL_NOT_IMPLEMENTED);
    return FALSE;
}

BOOL WINAPI WTSConnectSessionA(ULONG a, ULONG b, PSTR c, BOOL d) { (void)a; (void)b; (void)c; (void)d; return not_impl_bool(); }
BOOL WINAPI WTSConnectSessionW(ULONG a, ULONG b, PWSTR c, BOOL d) { (void)a; (void)b; (void)c; (void)d; return not_impl_bool(); }
BOOL WINAPI WTSDisconnectSession(HANDLE a, DWORD b, BOOL c) { (void)a; (void)b; (void)c; return not_impl_bool(); }
BOOL WINAPI WTSEnableChildSessions(BOOL a) { (void)a; return not_impl_bool(); }
BOOL WINAPI WTSEnumerateProcessesA(HANDLE a, DWORD b, DWORD c, PWTS_PROCESS_INFOA *d, DWORD *e) { (void)a; (void)b; (void)c; (void)d; (void)e; return not_impl_bool(); }
BOOL WINAPI WTSEnumerateProcessesW(HANDLE a, DWORD b, DWORD c, PWTS_PROCESS_INFOW *d, DWORD *e) { (void)a; (void)b; (void)c; (void)d; (void)e; return not_impl_bool(); }
BOOL WINAPI WTSEnumerateProcessesExA(HANDLE a, DWORD *b, DWORD c, LPSTR *d, DWORD *e) { (void)a; (void)b; (void)c; (void)d; (void)e; return not_impl_bool(); }
BOOL WINAPI WTSEnumerateProcessesExW(HANDLE a, DWORD *b, DWORD c, LPWSTR *d, DWORD *e) { (void)a; (void)b; (void)c; (void)d; (void)e; return not_impl_bool(); }
BOOL WINAPI WTSEnumerateServersA(LPSTR a, DWORD b, DWORD c, PWTS_SERVER_INFOA *d, DWORD *e) { (void)a; (void)b; (void)c; (void)d; (void)e; return not_impl_bool(); }
BOOL WINAPI WTSEnumerateServersW(LPWSTR a, DWORD b, DWORD c, PWTS_SERVER_INFOW *d, DWORD *e) { (void)a; (void)b; (void)c; (void)d; (void)e; return not_impl_bool(); }
BOOL WINAPI WTSEnumerateSessionsExA(HANDLE a, DWORD *b, DWORD c, PWTS_SESSION_INFO_1A *d, DWORD *e) { (void)a; (void)b; (void)c; (void)d; (void)e; return not_impl_bool(); }
BOOL WINAPI WTSEnumerateSessionsExW(HANDLE a, DWORD *b, DWORD c, PWTS_SESSION_INFO_1W *d, DWORD *e) { (void)a; (void)b; (void)c; (void)d; (void)e; return not_impl_bool(); }
BOOL WINAPI WTSLogoffSession(HANDLE a, DWORD b, BOOL c) { (void)a; (void)b; (void)c; return not_impl_bool(); }
BOOL WINAPI WTSQueryUserConfigA(LPSTR a, LPSTR b, WTS_CONFIG_CLASS c, LPSTR *d, DWORD *e) { (void)a; (void)b; (void)c; (void)d; (void)e; return not_impl_bool(); }
BOOL WINAPI WTSQueryUserConfigW(LPWSTR a, LPWSTR b, WTS_CONFIG_CLASS c, LPWSTR *d, DWORD *e) { (void)a; (void)b; (void)c; (void)d; (void)e; return not_impl_bool(); }
BOOL WINAPI WTSSendMessageA(HANDLE a, DWORD b, LPSTR c, DWORD d, LPSTR e, DWORD f, DWORD g, DWORD h, DWORD *i, BOOL j) { (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h; (void)i; (void)j; return not_impl_bool(); }
BOOL WINAPI WTSSendMessageW(HANDLE a, DWORD b, LPWSTR c, DWORD d, LPWSTR e, DWORD f, DWORD g, DWORD h, DWORD *i, BOOL j) { (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h; (void)i; (void)j; return not_impl_bool(); }
BOOL WINAPI WTSSetSessionInformationA(HANDLE a, DWORD b, WTS_INFO_CLASS c, PVOID d, DWORD e) { (void)a; (void)b; (void)c; (void)d; (void)e; return not_impl_bool(); }
BOOL WINAPI WTSSetSessionInformationW(HANDLE a, DWORD b, WTS_INFO_CLASS c, PVOID d, DWORD e) { (void)a; (void)b; (void)c; (void)d; (void)e; return not_impl_bool(); }
BOOL WINAPI WTSSetUserConfigA(LPSTR a, LPSTR b, WTS_CONFIG_CLASS c, LPSTR d, DWORD e) { (void)a; (void)b; (void)c; (void)d; (void)e; return not_impl_bool(); }
BOOL WINAPI WTSSetUserConfigW(LPWSTR a, LPWSTR b, WTS_CONFIG_CLASS c, LPWSTR d, DWORD e) { (void)a; (void)b; (void)c; (void)d; (void)e; return not_impl_bool(); }
BOOL WINAPI WTSShutdownSystem(HANDLE a, DWORD b) { (void)a; (void)b; return not_impl_bool(); }
BOOL WINAPI WTSStartRemoteControlSessionA(LPSTR a, ULONG b, BYTE c, USHORT d) { (void)a; (void)b; (void)c; (void)d; return not_impl_bool(); }
BOOL WINAPI WTSStartRemoteControlSessionW(LPWSTR a, ULONG b, BYTE c, USHORT d) { (void)a; (void)b; (void)c; (void)d; return not_impl_bool(); }
BOOL WINAPI WTSStopRemoteControlSession(ULONG a) { (void)a; return not_impl_bool(); }
BOOL WINAPI WTSTerminateProcess(HANDLE a, DWORD b, DWORD c) { (void)a; (void)b; (void)c; return not_impl_bool(); }
BOOL WINAPI WTSVirtualChannelClose(HANDLE a) { (void)a; return not_impl_bool(); }
HANDLE WINAPI WTSVirtualChannelOpen(HANDLE a, DWORD b, LPSTR c) { (void)a; (void)b; (void)c; SetLastError(ERROR_CALL_NOT_IMPLEMENTED); return NULL; }
HANDLE WINAPI WTSVirtualChannelOpenEx(DWORD a, LPSTR b, DWORD c) { (void)a; (void)b; (void)c; SetLastError(ERROR_CALL_NOT_IMPLEMENTED); return NULL; }
BOOL WINAPI WTSVirtualChannelPurgeInput(HANDLE a) { (void)a; return not_impl_bool(); }
BOOL WINAPI WTSVirtualChannelPurgeOutput(HANDLE a) { (void)a; return not_impl_bool(); }
BOOL WINAPI WTSVirtualChannelQuery(HANDLE a, WTS_VIRTUAL_CLASS b, PVOID *c, DWORD *d) { (void)a; (void)b; (void)c; (void)d; return not_impl_bool(); }
BOOL WINAPI WTSVirtualChannelRead(HANDLE a, ULONG b, PCHAR c, ULONG d, PULONG e) { (void)a; (void)b; (void)c; (void)d; (void)e; return not_impl_bool(); }
BOOL WINAPI WTSVirtualChannelWrite(HANDLE a, PCHAR b, ULONG c, PULONG d) { (void)a; (void)b; (void)c; (void)d; return not_impl_bool(); }
BOOL WINAPI WTSWaitSystemEvent(HANDLE a, DWORD b, DWORD *c) { (void)a; (void)b; (void)c; return not_impl_bool(); }
