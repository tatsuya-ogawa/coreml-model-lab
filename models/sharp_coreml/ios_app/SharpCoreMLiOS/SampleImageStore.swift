import Foundation

enum SampleImageStore {
    static let sourceURL = URL(string: "https://unsplash.com/photos/P3sEj29SHD8/download?force=true")!
    static let fileURL = FileManager.default.temporaryDirectory.appendingPathComponent("coala.jpg")

    static func imageData() async throws -> Data {
        if FileManager.default.fileExists(atPath: fileURL.path) {
            return try Data(contentsOf: fileURL)
        }

        let (downloadURL, response) = try await URLSession.shared.download(from: sourceURL)
        if let httpResponse = response as? HTTPURLResponse, !(200..<300).contains(httpResponse.statusCode) {
            throw URLError(.badServerResponse)
        }

        try? FileManager.default.removeItem(at: fileURL)
        try FileManager.default.moveItem(at: downloadURL, to: fileURL)
        return try Data(contentsOf: fileURL)
    }
}
