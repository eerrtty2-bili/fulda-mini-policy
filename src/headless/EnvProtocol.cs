using System.Text;
using System.Text.Json;

namespace SilentCorridor;

internal static class FrameIO
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        Converters = { new System.Text.Json.Serialization.JsonStringEnumConverter() }
    };

    public static void Write<T>(Stream output, T header, byte[]? binary = null)
    {
        byte[] json = JsonSerializer.SerializeToUtf8Bytes(header, JsonOptions);
        Span<byte> prefix = stackalloc byte[8];
        BitConverter.TryWriteBytes(prefix[..4], json.Length);
        BitConverter.TryWriteBytes(prefix.Slice(4, 4), binary?.Length ?? 0);
        output.Write(prefix);
        output.Write(json);
        if (binary is { Length: > 0 }) output.Write(binary);
        output.Flush();
    }

    public static bool TryRead<T>(Stream input, out T? header, out byte[] binary) where T : class
    {
        header = null;
        binary = Array.Empty<byte>();
        Span<byte> prefix = stackalloc byte[8];
        if (!ReadExact(input, prefix)) return false;
        int jsonLen = BitConverter.ToInt32(prefix[..4]);
        int binLen = BitConverter.ToInt32(prefix.Slice(4, 4));
        if (jsonLen <= 0 || jsonLen > 16 * 1024 * 1024 || binLen < 0 || binLen > 512 * 1024 * 1024)
            throw new InvalidDataException($"帧长度异常 json={jsonLen} bin={binLen}");
        byte[] jsonBytes = new byte[jsonLen];
        if (!ReadExact(input, jsonBytes)) throw new EndOfStreamException("帧 JSON 不完整");
        header = JsonSerializer.Deserialize<T>(jsonBytes, JsonOptions);
        if (binLen > 0)
        {
            binary = new byte[binLen];
            if (!ReadExact(input, binary)) throw new EndOfStreamException("帧二进制不完整");
        }
        return true;
    }

    private static bool ReadExact(Stream stream, Span<byte> buffer)
    {
        int read = 0;
        while (read < buffer.Length)
        {
            int n = stream.Read(buffer[read..]);
            if (n == 0) return read == 0 ? false : throw new EndOfStreamException("管道提前关闭");
            read += n;
        }
        return true;
    }

    public static string Sha256Hex(string path)
    {
        using var stream = File.OpenRead(path);
        byte[] hash = System.Security.Cryptography.SHA256.HashData(stream);
        return Convert.ToHexString(hash)[..16].ToLowerInvariant();
    }
}
